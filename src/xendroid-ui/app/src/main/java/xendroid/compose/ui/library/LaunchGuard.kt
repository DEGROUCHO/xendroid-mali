package xendroid.compose.ui.library

/** Lets one game launch through at a time, and none in the moment a launched game needs to
 *  cover the library. */
class LaunchGuard(private val settleMs: Long = 1000) {
    private var running = false
    private var finishedAt: Long? = null

    fun tryStart(nowMs: Long): Boolean {
        if (running || finishedAt?.let { nowMs - it < settleMs } == true) return false
        running = true
        return true
    }

    fun finish(nowMs: Long) {
        running = false
        finishedAt = nowMs
    }
}
