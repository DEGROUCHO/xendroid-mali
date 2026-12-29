package xendroid.compose.gamepad

import org.junit.Assert.assertEquals
import org.junit.Test

class LostPointersTest {
    @Test fun onlyClaimsMissingFromTheScreenAreLost() {
        assertEquals(setOf(2L), lostPointers(setOf(1L, 2L), setOf(1L, 7L)))
        assertEquals(emptySet<Long>(), lostPointers(setOf(1L), setOf(1L)))
        assertEquals(setOf(1L), lostPointers(setOf(1L), emptySet()))
    }
}
