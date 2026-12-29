package xendroid.compose

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class TranslationsTest {
    private val file = File("src/main/assets/lang/zh.txt")
    private val zh = Translations.parse(file.readLines().asSequence())

    @Test fun exactAndMissing() {
        assertEquals("设置", zh.translate("Settings"))
        assertEquals("No such string", zh.translate("No such string"))
    }

    @Test fun valuesGoToTheirPlace() {
        assertEquals("12 个游戏", zh.translate("12 games"))
        assertEquals("此文件夹中有 3 个游戏", zh.translate("3 games in this folder"))
        assertEquals("光盘 2 / 4", zh.translate("Disc 2 of 4"))
        assertEquals("已将 3 个存档复制到 Download/XenDroid-Saves/A \$1 (B)",
            zh.translate("3 saves copied to Download/XenDroid-Saves/A \$1 (B)"))
    }

    @Test fun everyLineIsWellFormed() {
        val slot = Regex("\\{\\d\\}")
        for (line in file.readLines()) {
            if (line.isBlank() || line.startsWith("#")) continue
            val parts = line.split('\t')
            assertEquals(line, 2, parts.size)
            assertTrue(line, parts[1].isNotBlank())
            assertEquals(line, slot.findAll(parts[0]).map { it.value }.toSet(),
                slot.findAll(parts[1]).map { it.value }.toSet())
        }
    }

    /** A string reworded in the code would silently fall back to English. */
    @Test fun everyPlainStringIsStillInTheCode() {
        val code = File("src/main/java").walk().filter { it.extension == "kt" }
            .joinToString("\n") { it.readText() }.replace(Regex("\"\\s*\\+\\s*\""), "")
        val stale = file.readLines().filter { !it.startsWith("#") && it.contains('\t') }
            .map { it.substringBefore('\t') }
            .filter { !it.contains('{') && !code.contains("\"" + it.replace("\"", "\\\"") + "\"") }
        assertEquals(emptyList<String>(), stale)
    }
}
