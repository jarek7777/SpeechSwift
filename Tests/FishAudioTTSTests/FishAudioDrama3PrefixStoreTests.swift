import Foundation
import MLX
import XCTest
@testable import FishAudioTTS

/// A prefilled prompt prefix may be reused only for a prompt whose rows match through
/// the snapshot position; restored caches must not alias the stored ones.
final class FishAudioDrama3PrefixStoreTests: XCTestCase {
    private func caches(_ value: Float) -> [Drama3Cache] {
        let c = Drama3Cache()
        c.keys = MLXArray([value])
        return [c]
    }

    func testRestoresOnlyMatchingPrefix() {
        let store = Drama3PrefixStore()
        let rows: [[Int32]] = [[1, 2, 3, 4, 5], [0, 0, 7, 8, 9]]
        store.save(rows: rows, position: 2, backbone: caches(1), tower: caches(2))

        // Same tokens through position 2, different text afterwards → reuse
        XCTAssertNotNil(store.restore(rows: [[1, 2, 3, 9, 9], [0, 0, 7, 1, 1]], position: 2))
        // Different reference code inside the prefix (any row) → no reuse
        XCTAssertNil(store.restore(rows: [[1, 2, 3, 4, 5], [0, 0, 6, 8, 9]], position: 2))
        // Token at the snapshot position itself differs (tower reads frame t + 1) → no reuse
        XCTAssertNil(store.restore(rows: [[1, 2, 4, 4, 5], [0, 0, 7, 8, 9]], position: 2))
        // Different snapshot position → no reuse
        XCTAssertNil(store.restore(rows: rows, position: 3))
    }

    func testRestoredCachesDoNotAliasStoredOnes() throws {
        let store = Drama3PrefixStore()
        let rows: [[Int32]] = [[1, 2, 3]]
        store.save(rows: rows, position: 1, backbone: caches(1), tower: caches(2))
        let first = try XCTUnwrap(store.restore(rows: rows, position: 1))
        first.backbone[0].keys = MLXArray([99] as [Float])   // generation appends to its caches
        let second = try XCTUnwrap(store.restore(rows: rows, position: 1))
        XCTAssertEqual(second.backbone[0].keys?.item(Float.self), 1)
        XCTAssertEqual(second.tower[0].keys?.item(Float.self), 2)
    }
}
