import XCTest
@testable import FishAudioTTS

/// Streaming chunk sizes: a growing schedule whose last size repeats; an empty
/// schedule keeps the fixed `streamingChunkFrames`.
final class FishAudioDrama3ChunkScheduleTests: XCTestCase {
    func testEmptyScheduleUsesFixedChunkFrames() {
        let options = FishAudioDrama3Options(streamingChunkFrames: 5)
        XCTAssertEqual((0..<4).map(options.streamingChunkSize(at:)), [5, 5, 5, 5])
    }

    func testScheduleGrowsAndRepeatsLastSize() {
        let options = FishAudioDrama3Options(streamingChunkFrames: 5, streamingChunkSchedule: [3, 6, 12])
        XCTAssertEqual((0..<6).map(options.streamingChunkSize(at:)), [3, 6, 12, 12, 12, 12])
    }

    func testValidationRejectsOutOfRangeSizes() {
        XCTAssertThrowsError(try FishAudioDrama3Options(streamingChunkSchedule: [3, 0]).validate())
        XCTAssertThrowsError(try FishAudioDrama3Options(streamingChunkSchedule: [129]).validate())
        XCTAssertNoThrow(try FishAudioDrama3Options(streamingChunkSchedule: [3, 6, 12]).validate())
    }
}
