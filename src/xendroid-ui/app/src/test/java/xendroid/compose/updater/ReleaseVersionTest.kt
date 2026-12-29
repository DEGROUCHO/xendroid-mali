package xendroid.compose.updater

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ReleaseVersionTest {
    @Test fun only_a_higher_number_is_an_update() {
        assertTrue(isNewerRelease("1.0.5", "1.0.4"))
        assertTrue(isNewerRelease("1.0.10", "1.0.9"))
        assertTrue(isNewerRelease("v1.1", "1.0.9"))
        assertFalse(isNewerRelease("1.0.4", "1.0.4"))
        assertFalse(isNewerRelease("1.0.4", "1.0.5"))
        assertFalse(isNewerRelease("1.0", "1.0.0"))
    }

    @Test fun a_development_build_is_never_replaced() {
        assertFalse(isNewerRelease("1.0.5", "q788-test"))
        assertFalse(isNewerRelease("nightly", "1.0.4"))
    }
}
