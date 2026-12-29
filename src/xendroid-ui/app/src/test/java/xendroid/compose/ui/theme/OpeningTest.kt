package xendroid.compose.ui.theme

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class OpeningTest {
    @Test
    fun ringStartsOffAsInTheSystemsOwnOpening() {
        for (q in 0..3) assertEquals(0f, quadrantLight(0f, q), 0f)
    }

    @Test
    fun quadrantsComeOnInOrder() {
        for (q in 0..2) assertTrue(quadrantLight(0.35f + q * 0.3f, q) > quadrantLight(0.35f + q * 0.3f, q + 1))
        for (q in 0..3) assertEquals(1f, quadrantLight(1.40f, q), 0.01f)
    }

    @Test
    fun onlyTheFirstPlayerStays() {
        assertEquals(1f, quadrantLight(2.6f, 0), 0.01f)
        for (q in 1..3) assertEquals(0f, quadrantLight(2.6f, q), 0.01f)
    }
}
