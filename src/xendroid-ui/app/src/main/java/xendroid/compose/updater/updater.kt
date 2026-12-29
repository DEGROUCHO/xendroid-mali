package xendroid.compose.updater

import xendroid.compose.ui.about.DonateNote
import xendroid.compose.l10n

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.util.Log
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.platform.LocalContext
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.google.gson.annotations.SerializedName
import retrofit2.Retrofit
import retrofit2.converter.gson.GsonConverterFactory
import retrofit2.http.GET
import xendroid.compose.BuildConfig
import okhttp3.OkHttpClient
import okhttp3.logging.HttpLoggingInterceptor


data class GithubRelease(
    @SerializedName("name")
    val name: String? = null,

    @SerializedName("tag_name")
    val tagName: String,

    @SerializedName("body")
    val changelog: String? = null,

    @SerializedName("html_url")
    val releaseUrl: String
)

sealed class UpdateResult {
    data class Available(
        val release: GithubRelease
    ) : UpdateResult()

    data class Latest(
        val commitHash: String
    ) : UpdateResult()
}

interface GithubApi {

    // This fork's own releases: upstream builds target Adreno and would replace the Mali work.
    @GET("repos/DEGROUCHO/xendroid-mali/releases/latest")
    suspend fun latestRelease(): GithubRelease
}

private const val PREFS_NAME = "updater"
private const val KEY_LAST_CHECK = "last_update_check"
private const val UPDATE_INTERVAL = 24 * 60 * 60 * 1000L

/** The check made by itself when the app opens: once a day. The menu entry always checks. */
fun shouldCheckForUpdates(context: Context): Boolean {
    val lastCheck = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        .getLong(KEY_LAST_CHECK, 0L)
    // A clock moved back must not silence the check for good.
    return System.currentTimeMillis() - lastCheck !in 0 until UPDATE_INTERVAL
}

/** Pure: is release [tag] (1.0.5) newer than the installed [current] (1.0.4)? A development
 *  build is not numbered like a release and is never replaced by one. */
fun isNewerRelease(tag: String, current: String): Boolean {
    fun parts(v: String): List<Int>? {
        val numbers = v.trim().removePrefix("v").split('.').map { it.toIntOrNull() }
        return if (null in numbers) null else numbers.filterNotNull()
    }
    val a = parts(tag) ?: return false
    val b = parts(current) ?: return false
    for (i in 0 until maxOf(a.size, b.size)) {
        val d = a.getOrElse(i) { 0 }.compareTo(b.getOrElse(i) { 0 })
        if (d != 0) return d > 0
    }
    return false
}

fun saveLastCheck(context: Context) {
    context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        .edit()
        .putLong(KEY_LAST_CHECK, System.currentTimeMillis())
        .apply()
}

private val retrofit = Retrofit.Builder()
    .baseUrl("https://api.github.com/")
    .client(
        OkHttpClient.Builder()
            .addInterceptor(
                HttpLoggingInterceptor().apply {
                    level = HttpLoggingInterceptor.Level.BODY
                }
            )
            .build()
    )
    .addConverterFactory(GsonConverterFactory.create())
    .build()


private val api = retrofit.create(GithubApi::class.java)


suspend fun checkForUpdates(): UpdateResult {

    Log.d("Updater", "Starting update check")

    val release = api.latestRelease()

    Log.d("Updater", "Release tag: ${release.tagName}")

    // Release builds are named after their tag (q636.1); the build type may add a suffix.
    val currentHash = BuildConfig.VERSION_NAME.removeSuffix("-debug")

    Log.d("Updater", "Current: $currentHash")

    val latestHash = release.tagName.trim()

    Log.d("Updater", "Latest: $latestHash")

    return if (isNewerRelease(latestHash, currentHash)) {
        UpdateResult.Available(release)
    } else {
        UpdateResult.Latest(currentHash)
    }
}

fun cleanChangelog(text: String): String {
    return text
        .replace(Regex("(?s)\\*\\*Full Changelog\\*\\*:.*"), "")
        .replace(Regex("https?://\\S+"), "")
        .replace("## What's Changed", "")
        .replace(Regex("\\* "), "• ")
        .replace(Regex("\n{3,}"), "\n\n")
        .trim()
}

@Composable
fun UpdateDialog(
    release: GithubRelease,
    onDismiss: () -> Unit
) {
    val context = LocalContext.current

    AlertDialog(
        onDismissRequest = onDismiss,

        title = {
            Text(l10n("Update available", "Aggiornamento disponibile"))
        },

        text = {
           Column {
           Column(
            modifier = Modifier
            .weight(1f, fill = false)
            .heightIn(max = 400.dp)
            .verticalScroll(rememberScrollState())
            ) {
                Text(
                    l10n("A new update is available for XenDroid.", "È disponibile un nuovo aggiornamento per XenDroid.")
                )

                Spacer(modifier = Modifier.height(16.dp))

                Text(
                    l10n("Version: ${release.tagName}", "Versione: ${release.tagName}")
                )

                Spacer(modifier = Modifier.height(16.dp))

                Text(
                    l10n("What's new:", "Novità:")
                )

                Spacer(modifier = Modifier.height(8.dp))

               Text(
                cleanChangelog(
                    release.changelog ?: l10n("No change description available.", "Nessuna descrizione delle modifiche disponibile.")
                )
            )

                Spacer(modifier = Modifier.height(16.dp))

                Text(
                    l10n("Do you want to download it now?", "Vuoi scaricarlo adesso?")
                )

                Spacer(modifier = Modifier.height(16.dp))

                Text(
                    l10n("Otherwise you will be asked again tomorrow.", "Altrimenti ti verrà chiesto di nuovo domani.")
                )
            }
            // Below the scrolling notes, so a long list of changes never hides it.
            DonateNote(l10n("Updates are free. A donation helps make the next ones.", "Gli aggiornamenti sono gratis. Una donazione aiuta a fare i prossimi."))
            }
        },

        confirmButton = {
            TextButton(
                onClick = {
                    val intent = Intent(
                        Intent.ACTION_VIEW,
                        Uri.parse(release.releaseUrl)
                    )

                    context.startActivity(intent)
                    onDismiss()
                }
            ) {
                Text(l10n("Yes", "Sì"))
            }
        },

        dismissButton = {
            TextButton(
                onClick = onDismiss
            ) {
                Text("No")
            }
        }
    )
}

@Composable
fun LatestVersionDialog(
    commitHash: String,
    onDismiss: () -> Unit
) {
    AlertDialog(
        onDismissRequest = onDismiss,

        title = {
            Text(l10n("No update available", "Nessun aggiornamento disponibile"))
        },

        text = {
            Column {
                Text(
                    l10n("You have the latest version: $commitHash", "Hai l'ultima versione: $commitHash")
                )
                DonateNote(l10n("Updates are free. A donation helps make the next ones.", "Gli aggiornamenti sono gratis. Una donazione aiuta a fare i prossimi."))
            }
        },

        confirmButton = {
            TextButton(
                onClick = onDismiss
            ) {
                Text("OK")
            }
        }
    )
}
