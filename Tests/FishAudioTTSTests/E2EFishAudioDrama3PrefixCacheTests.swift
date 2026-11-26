import AudioCommon
import Foundation
import MLX
import XCTest
@testable import FishAudioTTS

/// Prompt-prefix reuse must not change the output. Drama 3's backbone is hybrid
/// (full attention + GatedDeltaNet): resuming the prefill at the snapshot without the
/// DeltaNet convolution/recurrent states silently produces different audio, so the
/// test also checks that dropping those states is detected (sensitivity control).
final class E2EFishAudioDrama3PrefixCacheTests: XCTestCase {
    private let texts = ["Dzień dobry, jak się masz?",
                         "Jutro rano pojedziemy nad jezioro.",
                         "W poniedziałek zaczynamy nowy projekt z zespołem."]

    func testPrefixReuseIsExactAndSensitiveToDeltaNetState() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["FISH_DRAMA3_E2E"] == "1", let path = env["FISH_DRAMA3_BUNDLE"],
              let file = env["FISH_DRAMA3_REFERENCE_AUDIO"], let transcript = env["FISH_DRAMA3_REFERENCE_TEXT"] else {
            throw XCTSkip("Set FISH_DRAMA3_E2E=1, FISH_DRAMA3_BUNDLE, FISH_DRAMA3_REFERENCE_AUDIO, FISH_DRAMA3_REFERENCE_TEXT")
        }
        let model = try await FishAudioDrama3Model.fromBundle(URL(fileURLWithPath: path), memoryOptions: .unrestricted)
        let store = model.prefixStore
        try XCTSkipUnless(store.isEnabled, "FISH_DRAMA3_PREFIX_CACHE=0")
        let audio = try AudioFileLoader.load(url: URL(fileURLWithPath: file), targetSampleRate: 44100)
        let voice = try await model.encodeReferencePrompt(audio: audio, sampleRate: 44100, text: transcript)
        let greedy = FishAudioDrama3Options(maxFrames: 160, temperature: 0, topK: 1)
        func codes(_ text: String, _ references: [FishAudioReferencePrompt]) async throws -> [[Int]] {
            try await model.generateCodebooks(text: text, references: references, options: greedy).codes
        }

        // Reference: no reuse (snapshot still saved, so prefill chunk boundaries are identical)
        store.reuseSnapshots = false
        let expected = try await codes(texts[2], [voice])
        XCTAssertEqual(store.hits, 0)

        store.reuseSnapshots = true
        _ = try await codes(texts[0], [voice])
        _ = try await codes(texts[1], [voice])
        let hitsBefore = store.hits
        let cached = try await codes(texts[2], [voice])
        XCTAssertEqual(store.hits, hitsBefore + 1, "the same voice must reuse the snapshot")
        XCTAssertEqual(cached, expected, "prefix reuse must be bit-exact")

        // Sensitivity: restoring without DeltaNet state must be detectable
        store.restoresRecurrentState = false
        let broken = try await codes(texts[2], [voice])
        store.restoresRecurrentState = true
        XCTAssertNotEqual(broken, expected, "test cannot detect a missing DeltaNet state")

        // A different prefix (no reference voice) must not hit the voice snapshot
        let hitsBeforeOther = store.hits
        _ = try await codes(texts[2], [])
        XCTAssertEqual(store.hits, hitsBeforeOther)
    }
}
