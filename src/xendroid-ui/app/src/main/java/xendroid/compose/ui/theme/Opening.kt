package xendroid.compose.ui.theme

import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.size
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.graphics.BlendMode
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.CompositingStrategy
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/*
 * The app's opening, over the library while it loads. The console's power-on as a story: the
 * ring of light comes on quadrant by quadrant, flares, the first player's quadrant stays, and
 * the ring opens around the library. A tap goes straight to the last part.
 *
 * Times in seconds. The first frame matches the system's own opening (res/drawable/splash_ring).
 */

private const val FIRST_ON = 0.25f
private const val STEP = 0.30f            // from one quadrant to the next
private const val FLARE = 1.42f           // all four are on
private const val SETTLE = 2.05f          // the other three go out
private const val OPEN = 2.75f            // the ring starts to grow
internal const val OPENING_END = 3.45f

/** 0..1 between [from] and [to], eased at both ends. */
internal fun ramp(t: Float, from: Float, to: Float): Float {
    val x = ((t - from) / (to - from)).coerceIn(0f, 1f)
    return x * x * (3f - 2f * x)
}

/** How lit [quadrant] is at time [t]; above 1 while the whole ring flares. */
internal fun quadrantLight(t: Float, quadrant: Int): Float {
    val on = FIRST_ON + quadrant * STEP
    val lit = ramp(t, on, on + 0.22f)
    val flare = if (t in FLARE..SETTLE) sin((t - FLARE) / (SETTLE - FLARE) * Math.PI.toFloat()) * 1.1f else 0f
    val out = if (quadrant == 0) 0f else ramp(t, SETTLE, SETTLE + 0.45f)
    return lit * (1f + flare) * (1f - out)
}

@Composable
fun Opening(onEnd: () -> Unit) {
    val time = remember { mutableFloatStateOf(0f) }
    val skip = remember { mutableFloatStateOf(0f) }
    val end = rememberUpdatedState(onEnd)
    // Its own clock: with the system's animations off it would otherwise be one long still.
    LaunchedEffect(Unit) {
        val start = withFrameNanos { it }
        while (time.floatValue < OPENING_END) {
            withFrameNanos { time.floatValue = (it - start) / 1e9f + skip.floatValue }
        }
        end.value()
    }
    Box(
        Modifier
            .fillMaxSize()
            .pointerInput(Unit) {
                detectTapGestures { if (time.floatValue < OPEN) skip.floatValue += OPEN - time.floatValue }
            }
            .graphicsLayer { compositingStrategy = CompositingStrategy.Offscreen }
            .drawBehind {
                val t = time.floatValue
                val far = max(size.width, size.height)
                val warm = ramp(t, FIRST_ON, FLARE + 0.2f)
                drawRect(Color(0xFF050B05))
                drawRect(
                    Brush.radialGradient(listOf(Color(0xFF1C5A22), Color.Transparent), radius = far * 0.55f),
                    alpha = warm * 0.8f,
                )
                val hole = holeRadius(t, hypot(size.width, size.height) / 2f, LOGO_DP.dp.toPx() * RING_RADIUS)
                if (hole > 0f) drawCircle(Color.Black, hole, blendMode = BlendMode.Clear)
            },
        contentAlignment = Alignment.Center,
    ) {
        RingLogo(
            Modifier.size(LOGO_DP.dp).graphicsLayer {
                val t = time.floatValue
                // A small breath with the flare, then outwards past the edges of the screen.
                val breath = 1f + 0.05f * sin(ramp(t, FLARE - 0.1f, SETTLE) * Math.PI.toFloat())
                val s = breath * growth(t)
                scaleX = s
                scaleY = s
                alpha = 1f - ramp(t, OPEN + 0.3f, OPENING_END - 0.05f)
            },
            cross = { 1f - ramp(time.floatValue, OPEN, OPEN + 0.2f) },
        ) { quadrant ->
            // The whole ring is lit again as it opens.
            max(quadrantLight(time.floatValue, quadrant), ramp(time.floatValue, OPEN - 0.12f, OPEN + 0.12f))
        }
        Column(
            Modifier.offset(y = (LOGO_DP / 2 + 34).dp).graphicsLayer {
                val t = time.floatValue
                val shown = ramp(t, FLARE, FLARE + 0.45f)
                alpha = min(shown, 1f - ramp(t, OPEN - 0.1f, OPEN + 0.15f))
                translationY = (1f - shown) * 10.dp.toPx()
            },
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Text("XenDroid", color = Color.White, fontFamily = XdFont, fontWeight = FontWeight.Light, fontSize = 38.sp)
            Text("Ultimate Mali", color = Color(0xFFA6E84F), fontFamily = XdFont, fontSize = 17.sp)
        }
    }
}

/** Box side of the mark: the ring is as large as in the system's opening. */
private const val LOGO_DP = 186

private fun growth(t: Float): Float {
    val x = ((t - OPEN) / (OPENING_END - OPEN)).coerceIn(0f, 1f)
    return 1f + 11f * x * x * x
}

/** The library shows inside the ring as it grows. */
private fun holeRadius(t: Float, corner: Float, ring: Float): Float =
    if (t <= OPEN) 0f else min(ring * growth(t) * ramp(t, OPEN, OPEN + 0.25f), corner * 1.05f)
