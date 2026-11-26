import Foundation
import MLX

public struct FishAudioDrama3Options: Sendable {
    public var maxFrames: Int
    public var minFrames: Int
    public var temperature: Float
    public var topK: Int
    public var topP: Float
    public var seed: UInt64
    public var streamingChunkFrames: Int
    /// Growing chunk sizes for streaming (frames per delivery; the last size repeats).
    /// Small first chunk = early first audio, larger later chunks = fewer decoder calls.
    /// Empty = every chunk has `streamingChunkFrames` frames.
    public var streamingChunkSchedule: [Int]
    /// Sample on the GPU and pipeline frames (one host sync per frame, next frame's
    /// graph built while the GPU computes the current one). Same sampling
    /// distribution as the CPU path, different random stream.
    public var gpuSampling: Bool

    public init(maxFrames: Int = 2_048, minFrames: Int = 1, temperature: Float = 1,
                topK: Int = 30, topP: Float = 0.9, seed: UInt64 = 0, streamingChunkFrames: Int = 3,
                gpuSampling: Bool = true, streamingChunkSchedule: [Int] = []) {
        self.maxFrames = maxFrames; self.minFrames = minFrames; self.temperature = temperature
        self.topK = topK; self.topP = topP; self.seed = seed
        self.streamingChunkFrames = streamingChunkFrames
        self.streamingChunkSchedule = streamingChunkSchedule
        self.gpuSampling = gpuSampling
    }

    public func validate() throws {
        guard (1...8_192).contains(maxFrames), (0...maxFrames).contains(minFrames),
              temperature.isFinite, temperature >= 0, topP.isFinite, topP > 0, topP <= 1,
              (1...4_097).contains(topK), (1...128).contains(streamingChunkFrames),
              streamingChunkSchedule.allSatisfy({ (1...128).contains($0) }) else {
            throw FishAudioError.invalidInput("Invalid Drama 3 sampling or streaming options")
        }
    }
}

extension FishAudioDrama3Options {
    /// Frames in streaming chunk number `index` (0-based).
    func streamingChunkSize(at index: Int) -> Int {
        guard let last = streamingChunkSchedule.last else { return streamingChunkFrames }
        return index < streamingChunkSchedule.count ? streamingChunkSchedule[index] : last
    }
}

struct Drama3Sampler {
    var state: UInt64
    mutating func uniform() -> Double {
        state &+= 0x9e3779b97f4a7c15
        var z = state
        z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
        z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
        return Double((z ^ (z >> 31)) >> 11) / 9_007_199_254_740_992
    }

    mutating func sample(_ logits: [Float], temperature: Float, topK: Int, topP: Float,
                         suppressed: Int? = nil) throws -> Int {
        guard !logits.isEmpty, logits.allSatisfy(\.isFinite) else {
            throw FishAudioError.invalidInput("Drama 3 produced non-finite logits")
        }
        let sorted = logits.indices.filter { $0 != suppressed }.sorted {
            logits[$0] == logits[$1] ? $0 < $1 : logits[$0] > logits[$1]
        }
        guard let first = sorted.first else { throw FishAudioError.invalidInput("No valid Drama 3 tokens") }
        if temperature == 0 || topK == 1 { return first }
        // Upstream computes top-p over the full distribution, then drops the crossing token.
        let probabilities = sorted.map { exp(Double(($0 == first ? 0 : logits[$0] - logits[first])) / Double(max(temperature, 1e-5))) }
        let total = probabilities.reduce(0, +)
        var cumulative = 0.0, kept: [Int] = []
        for (rank, index) in sorted.enumerated() {
            cumulative += probabilities[rank] / total
            if rank > 0 && (rank >= topK || cumulative > Double(topP)) { break }
            kept.append(index)
        }
        let masses = kept.map { exp(Double(logits[$0] - logits[first]) / Double(max(temperature, 1e-5))) }
        let draw = uniform() * masses.reduce(0, +)
        var mass = 0.0
        for (index, probability) in zip(kept, masses) {
            mass += probability
            if draw < mass { return index }
        }
        return kept.last!
    }
}

/// GPU sampler with the same distribution as `Drama3Sampler.sample`: top-k and
/// top-p over the full (temperature-scaled) distribution, dropping the token that
/// crosses top-p, rank 0 always kept; a suppressed index gets zero mass.
/// Only the top-k candidates are sorted; normalisation uses logsumexp over all tokens.
struct Drama3GPUSampler {
    var key: MLXArray
    private var suppressMasks: [Int: MLXArray] = [:]
    private var kernels: [String: @Sendable ([MLXArray]) -> [MLXArray]] = [:]

    init(seed: UInt64) { key = MLX.key(seed) }

    private mutating func kernel(temperature: Float, topK: Int, topP: Float) -> @Sendable ([MLXArray]) -> [MLXArray] {
        let id = "\(temperature)/\(topK)/\(topP)"
        if let k = kernels[id] { return k }
        let t = max(temperature, 1e-5)
        // inputs: logits [V] float32 (suppressed already -inf), uniform-noise key
        let k = compile { (a: [MLXArray]) -> [MLXArray] in
            let scaled = a[0] / t
            let total = logSumExp(scaled, axis: -1, keepDims: true)
            let k = min(topK, scaled.dim(-1))
            let candidates = argPartition(-scaled, kth: k - 1, axis: -1)[..<k]
            let candidateLogits = take(scaled, candidates)
            let order = argSort(-candidateLogits)
            let sorted = take(candidateLogits, order)
            let cumulative = cumsum(exp(sorted - total))
            let ranks = MLXArray(Int32(0)..<Int32(k))
            let keep = (ranks .== 0) .|| (cumulative .<= topP)
            let pick = MLX.categorical(MLX.where(keep, sorted, MLXArray(-Float.infinity)), key: a[1])
            return [take(take(candidates, order), pick).asType(.int32)]
        }
        kernels[id] = k
        return k
    }

    mutating func sample(_ logits: MLXArray, temperature: Float, topK: Int, topP: Float,
                         suppressed: Int? = nil) -> MLXArray {
        var l = logits.asType(.float32).reshaped(-1)
        if let suppressed {
            let count = l.dim(0)
            let mask = suppressMasks[suppressed] ?? {
                var values = [Float](repeating: 0, count: count)
                values[suppressed] = -Float.infinity
                return MLXArray(values)
            }()
            suppressMasks[suppressed] = mask
            l = l + mask
        }
        if temperature == 0 || topK == 1 { return argMax(l).asType(.int32) }
        let (next, draw) = MLX.split(key: key)
        key = next
        return kernel(temperature: temperature, topK: topK, topP: topP)([l, draw])[0]
    }
}
