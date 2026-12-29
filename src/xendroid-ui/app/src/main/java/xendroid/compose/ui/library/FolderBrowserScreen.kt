package xendroid.compose.ui.library

import xendroid.compose.l10n

import android.content.Context
import androidx.activity.compose.BackHandler
import android.os.Build
import android.os.Environment
import android.os.storage.StorageManager
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.automirrored.filled.KeyboardArrowRight
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.ListItem
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.produceState
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/** What the browser shows of one directory. [readable] is false when Android refused the listing. */
data class FolderListing(
    val dirs: List<File> = emptyList(),
    val files: List<File> = emptyList(),
    val games: Int = 0,
    val readable: Boolean = true,
)

private val GAME_EXTENSIONS = setOf("iso", "xex", "zar")

/** Lists [dir] once: sub-directories and, when [withFiles], regular files, hidden entries skipped
 *  and sorted by name. [FolderListing.games] counts the entries that look like games. */
fun listFolder(dir: File, withFiles: Boolean): FolderListing {
    val entries = try {
        dir.listFiles()
    } catch (_: SecurityException) {
        null
    } ?: return FolderListing(readable = false)
    val dirs = ArrayList<File>()
    val files = ArrayList<File>()
    var games = 0
    for (entry in entries) {
        if (entry.name.startsWith(".")) continue
        if (entry.isDirectory) {
            dirs.add(entry)
        } else {
            if (entry.extension.lowercase() in GAME_EXTENSIONS) games++
            if (withFiles) files.add(entry)
        }
    }
    dirs.sortBy { it.name.lowercase() }
    files.sortBy { it.name.lowercase() }
    return FolderListing(dirs, files, games)
}

/** A browsable storage root: internal storage or a mounted removable volume. */
private data class StorageRoot(val label: String, val dir: File)

/**
 * Self-contained java.io.File directory browser for REAL-PATH (All Files Access) mode.
 * Replaces the SAF OPEN_DOCUMENT_TREE picker, which MIUI/HyperOS refuses. Starts at the
 * primary external storage root, lists subdirectories only (sorted, hidden skipped), and
 * lets the user confirm the current directory as the games folder.
 *
 * Mounted removable volumes (USB/SD) get a "volumes" level above the storage roots;
 * enumeration needs API 30+, below that only primary storage is offered.
 *
 * Two modes (the caller picks via which callback it passes):
 *  - folder-pick (default): [onFolderChosen] non-null -> a "Use this folder" button
 *    confirms the current directory; only sub-dirs are listed.
 *  - file-pick: [onFileChosen] non-null -> regular files are ALSO listed and tapping one
 *    returns its absolute path (used by "Install content / DLC" to pick a package).
 *
 * listFiles() may return null for an unreadable directory (e.g. Android/data) even with
 * All Files Access -- that is handled as "no entries" rather than a crash.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun FolderBrowserScreen(
    onFolderChosen: ((path: String) -> Unit)? = null,
    onFileChosen: ((path: String) -> Unit)? = null,
    onCancel: () -> Unit,
) {
    val context = LocalContext.current
    val roots = remember { enumerateStorageRoots(context) }

    // null = the volume-list level.
    var current by remember {
        mutableStateOf<File?>(if (roots.size > 1) null else roots.first().dir)
    }

    // Off the main thread: a folder with thousands of entries on an SD card takes seconds, long
    // enough for Android to declare the app stuck. Null while loading.
    val listing by produceState<FolderListing?>(null, current?.absolutePath) {
        value = null
        val dir = current
        value = if (dir == null) FolderListing()
        else withContext(Dispatchers.IO) { listFolder(dir, withFiles = onFileChosen != null) }
    }

    val atVolumeList = current == null
    val atVolumeRoot = current != null &&
        roots.any { it.dir.absolutePath == current!!.absolutePath }

    // The arrow and the system back button do the same: one level up, then out.
    val goUp = {
        val dir = current
        when {
            dir == null -> onCancel()
            atVolumeRoot -> if (roots.size > 1) current = null else onCancel()
            dir.parentFile != null -> current = dir.parentFile
            else -> onCancel()
        }
    }
    BackHandler(onBack = goUp)

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Text(
                        current?.absolutePath ?: l10n("Storage", "Archiviazione"),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        style = MaterialTheme.typography.titleMedium,
                    )
                },
                navigationIcon = {
                    IconButton(
                        onClick = goUp,
                    ) {
                        Icon(
                            Icons.AutoMirrored.Filled.ArrowBack,
                            contentDescription =
                                if (atVolumeList || (atVolumeRoot && roots.size == 1))
                                    l10n("Cancel", "Annulla") else l10n("Up", "Su"),
                        )
                    }
                },
            )
        },
    ) { padding ->
        Column(Modifier.fillMaxSize().padding(padding)) {
            // Action row: confirm the CURRENT directory (folder-pick only), or cancel.
            Row(
                Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp),
                horizontalArrangement = Arrangement.End,
            ) {
                TextButton(onClick = onCancel) { Text(l10n("Cancel", "Annulla")) }
                if (onFolderChosen != null && !atVolumeList) {
                    Spacer(Modifier.width(8.dp))
                    TextButton(onClick = { onFolderChosen(current!!.absolutePath) }) {
                        Text(l10n("Use this folder", "Usa questa cartella"))
                    }
                }
            }

            val shown = listing
            if (onFolderChosen != null && shown != null && shown.games > 0) {
                Text(
                    if (shown.games == 1) l10n("1 game in this folder", "1 gioco in questa cartella")
                    else l10n("${shown.games} games in this folder", "${shown.games} giochi in questa cartella"),
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 4.dp),
                )
            }

            if (atVolumeList) {
                LazyColumn(Modifier.fillMaxSize()) {
                    items(roots, key = { it.dir.absolutePath }) { root ->
                        ListItem(
                            headlineContent = {
                                Text(root.label, maxLines = 1, overflow = TextOverflow.Ellipsis)
                            },
                            supportingContent = {
                                Text(
                                    root.dir.absolutePath,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                    style = MaterialTheme.typography.bodySmall,
                                )
                            },
                            trailingContent = {
                                Icon(
                                    Icons.AutoMirrored.Filled.KeyboardArrowRight,
                                    contentDescription = l10n("Open", "Apri"),
                                )
                            },
                            modifier = Modifier.clickable { current = root.dir },
                        )
                    }
                }
            } else if (shown == null) {
                Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                    CircularProgressIndicator()
                }
            } else if (shown.dirs.isEmpty() && shown.files.isEmpty()) {
                Column(Modifier.fillMaxSize().padding(24.dp)) {
                    Text(
                        if (!shown.readable)
                            l10n("Android does not allow reading this folder. Move the games to another one.", "Android non permette di leggere questa cartella. Sposta i giochi in un'altra.")
                        else if (onFolderChosen != null)
                            l10n("No subfolders here. Use \"Use this folder\" to choose this folder.", "Nessuna sottocartella qui. Usa \"Usa questa cartella\" per scegliere questa cartella.")
                        else
                            l10n("Nothing here. Go up and choose another folder.", "Qui non c'è nulla. Torna su e scegli un'altra cartella."),
                        style = MaterialTheme.typography.bodyMedium,
                    )
                }
            } else {
                LazyColumn(Modifier.fillMaxSize()) {
                    items(shown.dirs, key = { it.absolutePath }) { dir ->
                        ListItem(
                            headlineContent = {
                                Text(dir.name, maxLines = 1, overflow = TextOverflow.Ellipsis)
                            },
                            trailingContent = {
                                Icon(
                                    Icons.AutoMirrored.Filled.KeyboardArrowRight,
                                    contentDescription = l10n("Open", "Apri"),
                                )
                            },
                            modifier = Modifier.clickable { current = dir },
                        )
                    }
                    if (onFileChosen != null) {
                        items(shown.files, key = { it.absolutePath }) { file ->
                            ListItem(
                                headlineContent = {
                                    Text(file.name, maxLines = 1, overflow = TextOverflow.Ellipsis)
                                },
                                modifier = Modifier.clickable { onFileChosen(file.absolutePath) },
                            )
                        }
                    }
                }
            }
        }
    }
}

/** Primary storage plus mounted removable volumes (API 30+; primary-only below). */
private fun enumerateStorageRoots(context: Context): List<StorageRoot> {
    val primary = Environment.getExternalStorageDirectory() ?: File("/")
    val roots = mutableListOf(StorageRoot(l10n("Internal storage", "Memoria interna"), primary))
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
        try {
            val sm = context.getSystemService(Context.STORAGE_SERVICE) as StorageManager
            for (volume in sm.storageVolumes) {
                if (volume.isPrimary) continue
                if (volume.state != Environment.MEDIA_MOUNTED &&
                    volume.state != Environment.MEDIA_MOUNTED_READ_ONLY
                ) {
                    continue
                }
                val dir = volume.directory ?: continue
                roots.add(StorageRoot(volume.getDescription(context) ?: dir.name, dir))
            }
        } catch (_: Exception) {
        }
    }
    return roots
}
