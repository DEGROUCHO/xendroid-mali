package xendroid.compose

import android.app.Activity
import android.content.Context
import android.content.Intent
import java.util.Locale

/**
 * UI language. Every user-visible string is written as l10n(english, italian); the other languages
 * come from assets/lang (see [Translations]), looked up by the English text. The choice is read
 * once per process (MainActivity / EmulatorHostActivity onCreate), and changing it restarts the app
 * so strings cached in objects (setting descriptions, schema labels) follow it too.
 */
object UiLanguage {
    const val SYSTEM = "system"
    const val ENGLISH = "en"
    const val ITALIAN = "it"
    const val CHINESE = "zh"
    private const val PREFS = "ui_language"
    private const val KEY = "language"

    @Volatile
    private var code: String = Locale.getDefault().language

    /** The strings of a language kept in a file; null for English and Italian. */
    @Volatile
    var translations: Translations? = null
        private set

    val italian: Boolean get() = code == ITALIAN

    val locale: Locale
        get() = when (code) {
            ITALIAN -> Locale.ITALIAN
            CHINESE -> Locale.SIMPLIFIED_CHINESE
            else -> Locale.ENGLISH
        }

    fun init(context: Context) {
        val choice = get(context)
        code = if (choice == SYSTEM) Locale.getDefault().language else choice
        translations = if (code == CHINESE) load(context, code) else null
    }

    private fun load(context: Context, language: String): Translations? = try {
        context.assets.open("lang/$language.txt").bufferedReader().useLines { Translations.parse(it) }
    } catch (_: java.io.IOException) {
        null
    }

    fun get(context: Context): String =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(KEY, SYSTEM) ?: SYSTEM

    /** Saves [value] and relaunches the app so every screen is rebuilt in the new language. */
    fun setAndRestart(activity: Activity, value: String) {
        activity.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putString(KEY, value).commit()
        val launch = activity.packageManager.getLaunchIntentForPackage(activity.packageName) ?: return
        activity.startActivity(launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TASK))
        activity.finishAffinity()
        Runtime.getRuntime().exit(0)
    }
}

fun l10n(en: String, it: String): String =
    if (UiLanguage.italian) it else UiLanguage.translations?.translate(en) ?: en
