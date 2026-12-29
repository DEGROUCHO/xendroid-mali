package xendroid.compose.ui.theme

import androidx.compose.foundation.layout.Spacer
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawWithCache
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke

/*
 * The app's mark: an X inside a ring of light with four quadrants, the first player's one lit.
 * Same proportions as the launcher icon and res/drawable/splash_ring.xml.
 */

internal const val RING_RADIUS = 0.40f      // of the box side; the glow needs the rest
private const val RING_WIDTH = 0.062f
private const val RING_GAP_DEG = 7.7f
private const val GLOW_STEPS = 9
private const val TURN_MS = 1500L

// Quadrants clockwise from the first player's (top left), as start angles.
private val QUADRANTS = floatArrayOf(180f, 270f, 0f, 90f)

/** The light goes around the ring, each quadrant fading behind it. */
@Composable
fun RunningRing(modifier: Modifier = Modifier) {
    // Its own clock: it has to run with the system's animations off too, or a long load looks stuck.
    val turn = remember { mutableFloatStateOf(0f) }
    LaunchedEffect(Unit) {
        while (true) withFrameNanos { turn.floatValue = (it / 1_000_000 % TURN_MS) * 4f / TURN_MS }
    }
    RingLogo(modifier) { quadrant ->
        val behind = (turn.floatValue - quadrant + 4f) % 4f
        // Comes on in a quarter of a step, fades over the next two.
        when {
            behind < 0.25f -> behind / 0.25f
            behind < 2.4f -> 1f - (behind - 0.25f) / 2.15f
            else -> 0f
        }
    }
}

/** [light] is how lit each quadrant is (0..1; above 1 it flares), [cross] the X's opacity. Both
 *  are read while drawing. */
@Composable
fun RingLogo(modifier: Modifier = Modifier, cross: () -> Float = { 1f }, light: (Int) -> Float) {
    Spacer(
        modifier.drawWithCache {
            val side = size.minDimension
            val origin = Offset((size.width - side) / 2f, (size.height - side) / 2f)
            val radius = side * RING_RADIUS
            val width = side * RING_WIDTH
            val box = Size(radius * 2, radius * 2)
            val corner = origin + Offset(side / 2f - radius, side / 2f - radius)
            // Glow from the outside in, then the tube and its bright core.
            val layers = List(GLOW_STEPS) { k ->
                Triple(Stroke(width * (2.7f - 1.6f * k / (GLOW_STEPS - 1))), Color(0xFF96F03C), 0.022f + 0.008f * k)
            } + listOf(
                Triple(Stroke(width), Color(0xFF9BE733), 1f),
                Triple(Stroke(width * 0.42f), Color(0xFFE6FFB8), 0.9f),
            )
            val off = Stroke(width)
            val facets = crossFacets(origin + Offset(side / 2f, side / 2f), radius / 0.299f)
            onDrawBehind {
                for (i in QUADRANTS.indices) {
                    val start = QUADRANTS[i] + RING_GAP_DEG / 2f
                    val sweep = 90f - RING_GAP_DEG
                    drawArc(Color(0x38BEEBB9), start, sweep, false, corner, box, style = off)
                    val on = light(i)
                    if (on > 0f) for ((stroke, color, alpha) in layers) {
                        drawArc(color, start, sweep, false, corner, box, alpha = (alpha * on).coerceAtMost(1f), style = stroke)
                    }
                }
                val solid = cross()
                if (solid > 0f) for ((path, color) in facets) drawPath(path, color, alpha = solid)
            }
        },
    )
}

/** The X: every arm has two faces, lit from above. [unit] is the mark's own size in pixels. */
private fun crossFacets(center: Offset, unit: Float): List<Pair<Path, Color>> {
    val tip = 0.176f
    val notch = 0.052f
    val edge = 0.076f
    fun face(sx: Float, sy: Float, vararg p: Float) = Path().apply {
        for (k in p.indices step 2) {
            val x = center.x + p[k] * sx * unit
            val y = center.y + p[k + 1] * sy * unit
            if (k == 0) moveTo(x, y) else lineTo(x, y)
        }
        close()
    }
    fun outer(sx: Float, sy: Float) = face(sx, sy, 0f, notch, edge, tip, tip, tip, 0f, 0f)
    fun inner(sx: Float, sy: Float) = face(sx, sy, 0f, 0f, tip, tip, tip, edge, notch, 0f)
    val lit = Color(0xFFFAFDFA)
    val side = Color(0xFFC4D6C2)
    val low = Color(0xFFE9F2E7)
    val shade = Color(0xFFAFC4AE)
    return listOf(
        outer(1f, -1f) to lit, inner(1f, -1f) to side, outer(-1f, -1f) to lit, inner(-1f, -1f) to side,
        inner(1f, 1f) to low, outer(1f, 1f) to shade, inner(-1f, 1f) to low, outer(-1f, 1f) to shade,
    )
}
