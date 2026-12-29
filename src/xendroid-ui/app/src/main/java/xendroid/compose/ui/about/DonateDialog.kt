package xendroid.compose.ui.about

import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Favorite
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import xendroid.compose.l10n

/** Shown each time the app is opened from the launcher; a game launched directly skips it. */
@Composable
fun DonateDialog(onDismiss: () -> Unit) {
    val context = LocalContext.current
    AlertDialog(
        onDismissRequest = onDismiss,
        icon = {
            Icon(Icons.Filled.Favorite, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
        },
        title = { Text(l10n("Hi! Want to support the project?", "Ciao! Vuoi sostenere il progetto?")) },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                Text(
                    l10n(
                        "XenDroid Mali is free. Donations help buy new devices, run more tests and make your games work better.",
                        "XenDroid Mali è gratis. Le donazioni servono a comprare nuovi dispositivi, fare più test e far girare meglio i tuoi giochi.",
                    ),
                )
                Spacer(Modifier.height(12.dp))
                Text(
                    l10n(
                        "$2, $5, $10, $20: whatever you like, it really helps. Thank you!",
                        "2, 5, 10, 20 $: quello che vuoi, fa davvero piacere. Grazie!",
                    ),
                )
            }
        },
        confirmButton = {
            Button(onClick = {
                onDismiss()
                openDonatePage(context)
            }) { Text(l10n("Donate on Ko-fi", "Dona su Ko-fi")) }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) { Text(l10n("Not now", "Non ora")) }
        },
    )
}

/** The short form for the end of another dialog: one line and the Ko-fi button. */
@Composable
fun DonateNote(
    text: String = l10n(
        "XenDroid Mali is free. If you like it, a donation keeps it going.",
        "XenDroid Mali è gratis. Se ti piace, una donazione lo fa andare avanti.",
    ),
    divider: Boolean = true,
) {
    val context = LocalContext.current
    Column(Modifier.padding(top = if (divider) 12.dp else 0.dp)) {
        if (divider) HorizontalDivider()
        Text(
            text,
            style = MaterialTheme.typography.bodySmall,
            modifier = Modifier.padding(top = 12.dp, bottom = 8.dp),
        )
        OutlinedButton(onClick = { openDonatePage(context) }) {
            Icon(Icons.Filled.Favorite, contentDescription = null, modifier = Modifier.size(18.dp))
            Text(l10n("Donate on Ko-fi", "Dona su Ko-fi"), modifier = Modifier.padding(start = 8.dp))
        }
    }
}
