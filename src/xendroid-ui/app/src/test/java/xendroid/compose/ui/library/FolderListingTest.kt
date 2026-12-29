package xendroid.compose.ui.library

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class FolderListingTest {
    @get:Rule val tmp = TemporaryFolder()

    @Test fun sortsSkipsHiddenAndCountsGames() {
        tmp.newFolder("b"); tmp.newFolder("A"); tmp.newFolder(".hidden")
        tmp.newFile("Halo.ISO"); tmp.newFile("gta.zar"); tmp.newFile("notes.txt"); tmp.newFile(".x.iso")
        val folders = listFolder(tmp.root, withFiles = false)
        assertEquals(listOf("A", "b"), folders.dirs.map { it.name })
        assertTrue(folders.files.isEmpty())
        assertEquals(2, folders.games)
        val all = listFolder(tmp.root, withFiles = true)
        assertEquals(listOf("gta.zar", "Halo.ISO", "notes.txt"), all.files.map { it.name })
    }

    @Test fun missingFolderIsUnreadableNotACrash() {
        assertFalse(listFolder(File(tmp.root, "gone"), withFiles = true).readable)
    }
}
