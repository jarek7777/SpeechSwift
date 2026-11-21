import Foundation
import MLX
import XCTest
@testable import FishAudioTTS

/// The GPU sampler must draw from the same distribution as `Drama3Sampler`
/// (different random stream): same top-k/top-p support, same renormalised masses.
final class FishAudioDrama3GPUSamplerTests: XCTestCase {
    private let probabilities: [Float] = [0.5, 0.25, 0.15, 0.07, 0.03]
    private var logits: [Float] { probabilities.map { log($0) } }

    private func frequencies(_ draws: [Int], count: Int) -> [Double] {
        var f = [Double](repeating: 0, count: count)
        for d in draws { f[d] += 1 }
        return f.map { $0 / Double(draws.count) }
    }

    private func gpuDraws(_ n: Int, seed: UInt64 = 1, temperature: Float = 1, topK: Int, topP: Float,
                          suppressed: Int? = nil) -> [Int] {
        var sampler = Drama3GPUSampler(seed: seed)
        let l = MLXArray(logits)
        return (0..<n).map { _ in
            sampler.sample(l, temperature: temperature, topK: topK, topP: topP, suppressed: suppressed).item(Int.self)
        }
    }

    func testMatchesCPUDistributionWithTopP() throws {
        // cumulative 0.5, 0.75, 0.9, 0.97 → top-p 0.95 keeps {0, 1, 2}
        let n = 3000
        let gpu = frequencies(gpuDraws(n, topK: 5, topP: 0.95), count: 5)
        var cpuSampler = Drama3Sampler(state: 3)
        let cpu = frequencies(try (0..<n).map { _ in try cpuSampler.sample(logits, temperature: 1, topK: 5, topP: 0.95) },
                              count: 5)
        let expected: [Double] = [0.5 / 0.9, 0.25 / 0.9, 0.15 / 0.9, 0, 0]
        for i in 0..<5 {
            XCTAssertEqual(gpu[i], expected[i], accuracy: 0.03, "GPU token \(i)")
            XCTAssertEqual(cpu[i], expected[i], accuracy: 0.03, "CPU token \(i)")
        }
    }

    func testTopKLimitsSupport() {
        let draws = Set(gpuDraws(400, topK: 2, topP: 1))
        XCTAssertEqual(draws, [0, 1])
    }

    func testSuppressedTokenNeverDrawn() {
        XCTAssertFalse(gpuDraws(400, topK: 5, topP: 1, suppressed: 0).contains(0))
        XCTAssertEqual(gpuDraws(1, temperature: 0, topK: 5, topP: 1, suppressed: 0), [1])
    }

    func testSeedIsRepeatable() {
        XCTAssertEqual(gpuDraws(50, seed: 42, topK: 5, topP: 1), gpuDraws(50, seed: 42, topK: 5, topP: 1))
        XCTAssertGreaterThan(Set(gpuDraws(50, seed: 42, topK: 5, topP: 1)).count, 1)
    }
}
