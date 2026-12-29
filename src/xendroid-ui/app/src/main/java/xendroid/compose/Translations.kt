package xendroid.compose

import java.util.concurrent.ConcurrentHashMap

/**
 * A language file: one string per line, English, a tab, the translation; '#' starts a comment and
 * \n is a line break. {0}, {1}... stand for values, so "{0} games" also translates "12 games".
 * A string missing from the file stays in English.
 */
class Translations private constructor(
    private val exact: Map<String, String>,
    private val templates: List<Template>,
) {
    private class Template(val literalLength: Int, val regex: Regex, val order: List<Int>, val text: String)

    // The answers for strings with values, the misses included (as the English text).
    private val resolved = ConcurrentHashMap<String, String>()

    val size: Int get() = exact.size + templates.size

    fun translate(english: String): String {
        exact[english]?.let { return it }
        resolved[english]?.let { return it }
        val result = templates.firstNotNullOfOrNull { it.apply(english) } ?: english
        // Counters and progress make new strings forever.
        if (resolved.size >= MAX_RESOLVED) resolved.clear()
        resolved[english] = result
        return result
    }

    private fun Template.apply(english: String): String? {
        val match = regex.matchEntire(english) ?: return null
        val values = order.withIndex().associate { (group, n) -> n to match.groupValues[group + 1] }
        return PLACEHOLDER.replace(text) { m -> values[m.groupValues[1].toInt()] ?: "" }
    }

    companion object {
        private const val MAX_RESOLVED = 512
        private val PLACEHOLDER = Regex("\\{(\\d)\\}")

        fun parse(lines: Sequence<String>): Translations {
            val exact = HashMap<String, String>()
            val templates = ArrayList<Template>()
            for (line in lines) {
                if (line.isBlank() || line.startsWith("#")) continue
                val tab = line.indexOf('\t')
                if (tab <= 0 || tab == line.lastIndex) continue
                val english = line.substring(0, tab).replace("\\n", "\n")
                val text = line.substring(tab + 1).replace("\\n", "\n")
                val slots = PLACEHOLDER.findAll(english).toList()
                if (slots.isEmpty()) {
                    exact[english] = text
                    continue
                }
                val pattern = StringBuilder()
                var at = 0
                for (slot in slots) {
                    pattern.append(Regex.escape(english.substring(at, slot.range.first))).append("(.*?)")
                    at = slot.range.last + 1
                }
                pattern.append(Regex.escape(english.substring(at)))
                templates += Template(
                    literalLength = english.length - 3 * slots.size,
                    regex = Regex(pattern.toString(), RegexOption.DOT_MATCHES_ALL),
                    order = slots.map { it.groupValues[1].toInt() },
                    text = text,
                )
            }
            // The most specific first: "{0} games in this folder" before "{0} games".
            templates.sortByDescending { it.literalLength }
            return Translations(exact, templates)
        }
    }
}
