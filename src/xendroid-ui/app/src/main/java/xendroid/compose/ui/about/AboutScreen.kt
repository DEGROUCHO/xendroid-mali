package xendroid.compose.ui.about

import xendroid.compose.l10n

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.webkit.WebView
import android.widget.Toast
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import xendroid.compose.Emulator

private val TITLE get() = l10n("Xendroid — Xbox 360 emulation on Android.", "Xendroid — emulazione Xbox 360 su Android.")

private const val DONATE_URL = "https://ko-fi.com/degroucho"

fun openDonatePage(context: Context) {
    runCatching { context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(DONATE_URL))) }
        .onFailure { Toast.makeText(context, DONATE_URL, Toast.LENGTH_LONG).show() }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AboutScreen(onBack: () -> Unit) {
    val context = LocalContext.current
    var showLicenses by remember { mutableStateOf(false) }

    val versionName = remember {
        runCatching {
            context.packageManager.getPackageInfo(context.packageName, 0).versionName
        }.getOrNull() ?: "?"
    }
    // simple_device_info() is a JNI instance method; Emulator.get may be null before
    // load_library() on delay-load devices. Guard it.
    val deviceInfo = remember {
        runCatching { Emulator.get?.simple_device_info() }.getOrNull()
            ?: l10n("Device information not available (emulator not loaded yet).", "Informazioni sul dispositivo non disponibili (emulatore non ancora caricato).")
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text(l10n("About", "Informazioni")) },
                navigationIcon = {
                    IconButton(onClick = onBack) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = l10n("Back", "Indietro"))
                    }
                },
            )
        }
    ) { padding ->
        Column(
            Modifier.fillMaxSize().padding(padding).padding(16.dp)
                .verticalScroll(rememberScrollState()),
        ) {
            Text("xendroid", style = MaterialTheme.typography.headlineSmall)
            Text(l10n("Version $versionName", "Versione $versionName"), style = MaterialTheme.typography.bodyMedium)
            Spacer(Modifier.height(16.dp))

            Text(l10n("Credits", "Crediti"), style = MaterialTheme.typography.titleMedium)
            Text(TITLE, style = MaterialTheme.typography.bodyMedium)
            Spacer(Modifier.height(16.dp))

            Text(l10n("Device", "Dispositivo"), style = MaterialTheme.typography.titleMedium)
            SelectionContainerText(deviceInfo)
            Spacer(Modifier.height(16.dp))

            Text(l10n("Support the project", "Sostieni il progetto"), style = MaterialTheme.typography.titleMedium)
            Text(
                l10n(
                    "The app is free. If it runs your games, a small donation helps the work go on.",
                    "L'app è gratuita. Se fa girare i tuoi giochi, una piccola donazione aiuta ad andare avanti.",
                ),
                style = MaterialTheme.typography.bodyMedium,
            )
            Spacer(Modifier.height(8.dp))
            Button(onClick = { openDonatePage(context) }) { Text(l10n("Donate on Ko-fi", "Dona su Ko-fi")) }
            Spacer(Modifier.height(16.dp))

            Button(onClick = { showLicenses = true }) { Text(l10n("Open source licenses", "Licenze open source")) }
        }
    }

    if (showLicenses) {
        AlertDialog(
            onDismissRequest = { showLicenses = false },
            confirmButton = { TextButton(onClick = { showLicenses = false }) { Text("OK") } },
            title = { Text(l10n("Licenses", "Licenze")) },
            text = {
                AndroidView(
                    factory = { ctx ->
                        WebView(ctx).apply { loadUrl("file:///android_asset/licenses.html") }
                    },
                    modifier = Modifier.fillMaxWidth().height(400.dp),
                )
            },
        )
    }
}

@Composable
private fun SelectionContainerText(text: String) {
    SelectionContainer {
        Text(text, style = MaterialTheme.typography.bodySmall)
    }
}
