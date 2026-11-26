import Foundation
import MLX

extension Drama3Network {
    func generate(_ input: FishAudioModelInput, options: FishAudioDrama3Options,
                  memoryOptions: FishAudioMemoryOptions = .unrestricted,
                  prefix: Drama3Prefix? = nil) throws -> FishAudioGeneratedCodebooks {
        let generator = try Drama3FrameGenerator(network: self, input: input, options: options,
                                                 memoryOptions: memoryOptions, prefix: prefix)
        var codes = Array(repeating: [Int](), count: config.tower.codebookCount)
        while let frame = try generator.next() {
            for i in codes.indices { codes[i].append(frame[i]) }
        }
        return FishAudioGeneratedCodebooks(codes: codes)
    }
}

/// Prompt prefix shared between requests (system text + reference voices + start of the
/// user turn). Its prefilled caches are kept and reused: MLX arrays are immutable,
/// so a snapshot is just a set of references.
struct Drama3Prefix {
    let store: Drama3PrefixStore
    /// Tokens of the prompt that do not depend on the text being synthesised.
    let length: Int
}

final class Drama3PrefixStore: @unchecked Sendable {
    private struct Entry {
        let rows: [[Int32]]          // prompt rows [0...position] the snapshot depends on
        let backbone: [Drama3Cache]
        let tower: [Drama3Cache]
    }
    private let lock = NSLock()
    private var entries: [Entry] = []   // most recent last
    private let capacity = 4
    /// Kill switch: `FISH_DRAMA3_PREFIX_CACHE=0` disables prefix reuse (full prefill per request).
    let isEnabled: Bool
    private var _reuseSnapshots = true
    private var _restoresRecurrentState = true
    private var _hits = 0

    init(isEnabled: Bool = ProcessInfo.processInfo.environment["FISH_DRAMA3_PREFIX_CACHE"] != "0") {
        self.isEnabled = isEnabled
    }

    /// Test hook: false = snapshots are still saved (same prefill chunk boundaries) but never restored.
    var reuseSnapshots: Bool {
        get { lock.lock(); defer { lock.unlock() }; return _reuseSnapshots }
        set { lock.lock(); _reuseSnapshots = newValue; lock.unlock() }
    }
    /// Test hook (sensitivity control): false = restore drops the GatedDeltaNet
    /// convolution/recurrent states, which must change the generated audio.
    var restoresRecurrentState: Bool {
        get { lock.lock(); defer { lock.unlock() }; return _restoresRecurrentState }
        set { lock.lock(); _restoresRecurrentState = newValue; lock.unlock() }
    }
    /// Number of successful restores.
    var hits: Int { lock.lock(); defer { lock.unlock() }; return _hits }

    private static func copy(_ caches: [Drama3Cache]) -> [Drama3Cache] {
        caches.map { c in
            let n = Drama3Cache()
            n.keys = c.keys; n.values = c.values; n.convolution = c.convolution; n.recurrent = c.recurrent
            return n
        }
    }

    func restore(rows: [[Int32]], position: Int) -> (backbone: [Drama3Cache], tower: [Drama3Cache])? {
        lock.lock(); defer { lock.unlock() }
        guard _reuseSnapshots, let index = entries.lastIndex(where: { e in
            e.rows[0].count == position + 1 && zip(e.rows, rows).allSatisfy { $0 == Array($1.prefix(position + 1)) }
        }) else { return nil }
        let entry = entries.remove(at: index)
        entries.append(entry)
        _hits += 1
        let backbone = Self.copy(entry.backbone), tower = Self.copy(entry.tower)
        if !_restoresRecurrentState {
            for c in backbone + tower { c.convolution = nil; c.recurrent = nil }
        }
        return (backbone, tower)
    }

    func save(rows: [[Int32]], position: Int, backbone: [Drama3Cache], tower: [Drama3Cache]) {
        lock.lock(); defer { lock.unlock() }
        entries.append(Entry(rows: rows.map { Array($0.prefix(position + 1)) },
                             backbone: Self.copy(backbone), tower: Self.copy(tower)))
        if entries.count > capacity { entries.removeFirst() }
    }
}

/// One utterance's frame iterator, shared by buffered and incremental synthesis.
final class Drama3FrameGenerator {
    private let network: Drama3Network
    private let options: FishAudioDrama3Options
    private let memoryOptions: FishAudioMemoryOptions
    private let backboneCaches: [Drama3Cache]
    private let towerCaches: [Drama3Cache]
    private var h: MLXArray
    private var frame: MLXArray
    private var history: [Int]
    private var sampler: Drama3Sampler
    private var count = 0
    private var finished = false
    // GPU path: last 16 history tokens on the device, pending (already queued) frame
    private var gpuSampler: Drama3GPUSampler
    private var recent: MLXArray
    private var pending: LazyFrame?

    private struct LazyFrame {
        let codes: MLXArray    // [codebookCount] int32: semantic code + residual codes
        let frame: MLXArray    // [1, 1, 1 + codebookCount] next backbone input
        let hidden: MLXArray   // backbone output for `frame`
        let recent: MLXArray   // history window including this frame's token
    }

    init(network: Drama3Network, input: FishAudioModelInput, options: FishAudioDrama3Options,
         memoryOptions: FishAudioMemoryOptions = .unrestricted, prefix: Drama3Prefix? = nil) throws {
        try options.validate()
        let config = network.config
        guard input.rowCount == config.tower.codebookCount + 1, input.tokenCount > 0,
              input.tokenCount <= FishAudioDrama3Prompt.maximumRows,
              input.tokenCount + options.maxFrames <= config.text.maxSequenceLength else {
            throw FishAudioError.invalidInput("Drama 3 prompt does not fit the context")
        }
        let frames = input.asMLXArray().transposed(0, 2, 1)
        var backboneCaches = (0..<config.text.layerCount).map { _ in Drama3Cache() }
        var towerCaches = (0..<(network.tower.sharedLayers.count + network.tower.residualLayers.count)).map { _ in Drama3Cache() }
        var lastHidden: MLXArray?
        // Tower prefill at position t reads frame t + 1, so the snapshot stops one token
        // before the end of the shared prefix: everything it depends on is shared.
        let snapshot = (prefix?.length ?? 0) - 1
        var resumeAt = 0
        if let prefix, snapshot > 0, snapshot < input.tokenCount,
           let restored = prefix.store.restore(rows: input.rows, position: snapshot) {
            backboneCaches = restored.backbone
            towerCaches = restored.tower
            resumeAt = snapshot
        }
        func prefill(_ range: Range<Int>) throws {
            for start in stride(from: range.lowerBound, to: range.upperBound, by: 128) {
                try Task.checkCancellation()
                let end = min(start + 128, range.upperBound)
                let h = network.hidden(frames[0..., start..<end, 0...], caches: backboneCaches)
                let pairedEnd = min(end, input.tokenCount - 1)
                if pairedEnd > start {
                    network.tower.prefill(h[0..., 0..<(pairedEnd - start), 0...], frames: frames[0..., start..<pairedEnd, 0...],
                                          next: frames[0..., (start + 1)..<(pairedEnd + 1), 0...], caches: towerCaches)
                }
                eval([h] + backboneCaches.flatMap(\.arrays) + towerCaches.flatMap(\.arrays))
                memoryOptions.trimCache()
                lastHidden = h[0..., (h.dim(1) - 1)..., 0...]
            }
        }
        if resumeAt == 0, let prefix, snapshot > 0, snapshot < input.tokenCount {
            try prefill(0..<snapshot)
            prefix.store.save(rows: input.rows, position: snapshot, backbone: backboneCaches, tower: towerCaches)
            resumeAt = snapshot
        }
        try prefill(resumeAt..<input.tokenCount)
        self.network = network
        self.options = options
        self.memoryOptions = memoryOptions
        self.backboneCaches = backboneCaches
        self.towerCaches = towerCaches
        h = lastHidden!
        frame = frames[0..., (input.tokenCount - 1)..., 0...]
        history = input.rows[0].map(Int.init)
        sampler = Drama3Sampler(state: options.seed)
        gpuSampler = Drama3GPUSampler(seed: options.seed)
        let row: [Int32] = input.rows[0].map { Int32($0) }
        let tail = Array(row[max(0, row.count - 16)...])
        recent = MLXArray(Array(repeating: Int32(-1), count: 16 - tail.count) + tail)
    }

    /// Builds (lazily) one whole frame: semantic sample → tower → next backbone step.
    /// Nothing here waits for the GPU.
    private func buildFrame(hidden: MLXArray, frame: MLXArray, recent: MLXArray, index: Int) -> LazyFrame {
        let config = network.config
        let eosIndex = config.tower.vocabularySize
        let logits = network.semanticHead(hidden)
        let suppressed = index < options.minFrames ? eosIndex : nil
        var main = gpuSampler.sample(logits, temperature: options.temperature, topK: options.topK,
                                     topP: options.topP, suppressed: suppressed)
        if options.temperature > 0 {
            // Repetition guard of the CPU path: resample when the token occurred in the last 16
            let alternative = gpuSampler.sample(logits, temperature: 1, topK: 30, topP: 0.95, suppressed: suppressed)
            let repeated = (main .!= Int32(eosIndex)) .&& any(recent .== (main + Int32(config.semanticStartTokenId)))
            main = MLX.where(repeated, alternative, main)
        }
        let codes = network.tower.decodeLazy(hidden, code: main.reshaped(1, 1), frame: frame, caches: towerCaches) {
            self.gpuSampler.sample($0, temperature: self.options.temperature, topK: self.options.topK, topP: self.options.topP)
        }
        let token = main.reshaped(1, 1) + Int32(config.semanticStartTokenId)
        let next = concatenated([token] + codes, axis: -1).reshaped(1, 1, 1 + codes.count)
        let hiddenNext = network.hidden(next, caches: backboneCaches)
        return LazyFrame(codes: concatenated(codes, axis: -1).reshaped(-1), frame: next, hidden: hiddenNext,
                         recent: concatenated([recent[1...], token.reshaped(1)]))
    }

    private func enqueue(_ f: LazyFrame) {
        asyncEval([f.codes, f.hidden, f.recent] + backboneCaches.flatMap(\.arrays) + towerCaches.flatMap(\.arrays))
    }

    private func nextGPU() throws -> [Int]? {
        let eosIndex = network.config.tower.vocabularySize
        let current: LazyFrame
        if let pending { current = pending } else {
            current = buildFrame(hidden: h, frame: frame, recent: recent, index: count)
            enqueue(current)
        }
        // Speculative next frame: its graph is built while the GPU computes `current`.
        // After EOS it is simply discarded (the caches are not reused).
        var speculative: LazyFrame?
        if count + 1 < options.maxFrames {
            let s = buildFrame(hidden: current.hidden, frame: current.frame, recent: current.recent, index: count + 1)
            enqueue(s)
            speculative = s
        }
        let codes = current.codes.asArray(Int32.self).map(Int.init)
        if codes[0] == eosIndex {
            guard count > 0 else { throw FishAudioError.invalidInput("Drama 3 generated no audio") }
            finished = true
            pending = nil
            return nil
        }
        pending = speculative
        memoryOptions.trimCache()
        count += 1
        return codes
    }

    func next() throws -> [Int]? {
        try Task.checkCancellation()
        if finished { return nil }
        guard count < options.maxFrames else { throw FishAudioError.generationLimit(options.maxFrames) }
        if options.gpuSampling { return try nextGPU() }
        let config = network.config
        let eosIndex = config.tower.vocabularySize
        let logits = network.semanticHead(h).asType(.float32).asArray(Float.self)
        let suppressed = count < options.minFrames ? eosIndex : nil
        var main = try sampler.sample(logits, temperature: options.temperature, topK: options.topK, topP: options.topP, suppressed: suppressed)
        if main != eosIndex, history.suffix(16).contains(config.semanticStartTokenId + main), options.temperature > 0 {
            main = try sampler.sample(logits, temperature: 1, topK: 30, topP: 0.95, suppressed: suppressed)
        }
        if main == eosIndex {
            guard count > 0 else { throw FishAudioError.invalidInput("Drama 3 generated no audio") }
            finished = true
            return nil
        }
        let next = try network.tower.decode(h, code: main, frame: frame, caches: towerCaches) { logits in
            try sampler.sample(logits.asType(.float32).asArray(Float.self), temperature: options.temperature,
                               topK: options.topK, topP: options.topP)
        }
        let token = config.semanticStartTokenId + main
        history.append(token)
        frame = MLXArray(([token] + next).map(Int32.init)).reshaped(1, 1, 1 + next.count)
        h = network.hidden(frame, caches: backboneCaches)
        eval([h] + backboneCaches.flatMap(\.arrays) + towerCaches.flatMap(\.arrays))
        memoryOptions.trimCache()
        count += 1
        return next
    }
}
