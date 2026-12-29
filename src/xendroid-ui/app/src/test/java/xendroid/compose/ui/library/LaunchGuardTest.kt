package xendroid.compose.ui.library

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class LaunchGuardTest {
    @Test fun a_second_tap_does_not_launch_again() {
        val g = LaunchGuard(settleMs = 1000)
        assertTrue(g.tryStart(0))
        assertFalse(g.tryStart(5000))
        g.finish(6000)
        assertFalse(g.tryStart(6500))
        assertTrue(g.tryStart(7000))
    }
}
