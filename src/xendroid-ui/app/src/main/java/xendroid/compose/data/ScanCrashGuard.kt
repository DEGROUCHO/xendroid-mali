package xendroid.compose.data

import android.util.Log
import java.io.File

/**
 * Keeps one damaged file from closing the app on every scan. Reading a game's data runs native
 * code, and a crash there can't be caught: the file about to be read is written down first, so
 * the next start knows which one it was. A file that was being read when the app died twice is
 * left unread until it changes or the app is updated.
 */
class ScanCrashGuard(private val dir: File, private val appStamp: Long) {
    private val marker = File(dir, "scan_reading.txt")
    private val listFile = File(dir, "scan_unreadable.txt")
    private val strikes = HashMap<String, Int>()
    private var loaded = false

    private fun keyOf(file: File) = "${file.length()}|${file.lastModified()}|${file.absolutePath}"

    /** Call once at the start of a scan. */
    fun load() {
        if (loaded) return
        loaded = true
        runCatching {
            val lines = if (listFile.exists()) listFile.readLines() else emptyList()
            if (lines.firstOrNull() == appStamp.toString()) {
                for (line in lines.drop(1)) {
                    val count = line.substringBefore('|').toIntOrNull() ?: continue
                    strikes[line.substringAfter('|')] = count
                }
            }
            if (marker.exists()) {
                val key = marker.readText()
                marker.delete()
                if (key.isNotEmpty()) {
                    strikes[key] = (strikes[key] ?: 0) + 1
                    Log.w(TAG, "the app closed while reading $key (${strikes[key]} times)")
                    save()
                }
            }
        }
    }

    /** Runs [read], which may crash the process, or returns null for a file known to do so. */
    fun <T : Any> read(file: File, read: () -> T?): T? {
        val key = keyOf(file)
        if ((strikes[key] ?: 0) >= MAX_STRIKES) return null
        val marked = runCatching { marker.writeText(key) }.isSuccess
        try {
            return read()
        } finally {
            if (marked) marker.delete()
        }
    }

    private fun save() {
        val text = buildString {
            append(appStamp).append('\n')
            for ((key, count) in strikes) append(count).append('|').append(key).append('\n')
        }
        val tmp = File(dir, listFile.name + ".tmp")
        tmp.writeText(text)
        tmp.renameTo(listFile)
    }

    private companion object {
        const val TAG = "ScanCrashGuard"
        // Once can be the player closing the app during a scan.
        const val MAX_STRIKES = 2
    }
}
