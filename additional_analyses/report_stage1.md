# Stage 1: do the two storm size metrics respond differently to temperature?

RE is the effective radius. RA = sqrt(A/π) is the equivalent radius of the radar object with area A.
Brackets give 95% confidence intervals from 10,000 bootstrap resamples of whole storm systems.

## Main findings

1. The two metrics agree weakly from event to event (r = 0.27), but the agreement is statistically significant.
2. Across all 1449 events of Figure 7a, their disagreement does not change with air temperature or dew point.
3. In those 1449 events neither metric changes detectably with temperature. The clear negative slopes of Figure 4b
   appear only in its subset of 115 to 118 intense events (the top 10% of rain intensity for their temperature).
4. In that intense subset RE falls about twice as fast with air temperature as RA. The difference is borderline
   for air temperature and inconclusive for dew point.
5. The hypothesis that event selection matters more than size definition is not established. The estimates point
   towards it for dew point and against it for air temperature, and neither contrast is statistically clear.
6. The point-based bars in Figure 4 show the sensitivity of √RE, not RE, so they are about half the true size.

## Analysis 1: agreement between the metrics

Pearson r = 0.27 [0.21, 0.32] and Spearman ρ = 0.27 [0.22, 0.32], both p < 0.001, n = 1449.
The metrics share about 7% of their variance. The colours in panels (a) and (b) show no visible pattern with temperature.

RE is typically 29% of RA (median) and exceeds it in 4% of events. Part of this offset is built in: RE is a
rain-weighted mean distance, so uniform rain over a perfect circle centred on the gauge would give RE = 2/3 RA.
A constant offset does not affect the temperature slopes.

## Analysis 2: disagreement against temperature

| ln(RE/RA) against | Slope (per °C) | p | R² | n |
|---|---|---|---|---|
| Air temperature | 0.001 [−0.010, 0.012] | 0.83 | <0.001 | 1449 |
| Dew point | 0.001 [−0.009, 0.011] | 0.78 | <0.001 | 1449 |

Intervals in this table are from the regression and allow for dependence within storm systems.
No value was zero, negative or missing, so nothing was excluded before taking logarithms.

There is slight curvature with air temperature (p = 0.02 for a quadratic term): RE/RA is a little lower in the
coldest and warmest events. It explains 0.5% of the variance. For dew point the curvature is not clear (p = 0.05).

## Analysis 3: temperature sensitivities

Each row uses one set of events and one temperature for both metrics. Values are % per °C.

| Events | RE | RA | Area A | RE/RA (difference) | p |
|---|---|---|---|---|---|
| Figure 7a, Tair, n = 1449 | −0.1 [−1.1, 0.9] | −0.3 [−1.1, 0.6] | −0.5 [−2.2, 1.2] | 0.1 [−0.9, 1.2] | 0.83 |
| Figure 7a, Tdew, n = 1449 | 0.3 [−0.7, 1.3] | 0.2 [−0.6, 1.0] | 0.4 [−1.2, 1.9] | 0.1 [−0.9, 1.2] | 0.78 |
| Figure 4b, Tair, n = 115 | −5.6 [−8.7, −2.7] | −2.7 [−4.9, −0.8] | −5.4 [−9.5, −1.6] | −3.0 [−5.6, −0.1] | 0.03 |
| Figure 4b, Tdew, n = 118 | −4.9 [−8.0, −1.9] | −2.8 [−5.1, −1.0] | −5.6 [−9.9, −2.0] | −2.1 [−4.7, 0.8] | 0.13 |

Compare RE with RA, because both are radii. The area value is about twice the RA value by construction.
The slope of ln(RE/RA) equals the difference between the two slopes to within rounding error (10⁻¹⁷).

**All events.** The metrics cannot be told apart, and any difference is small: equivalence would hold for a
margin of 1.0 % per °C. Both slopes are near zero, so this is agreement on "no trend", not on a decrease.

**Intense events.** For air temperature p ranges from 0.03 to 0.08 depending on how the error is estimated, so
treat the difference as borderline. For dew point the result is inconclusive, not evidence of equality:
differences up to about 4 % per °C remain possible.

**Possible explanation.** RE divides by total rain, including rain at the centre, where the distance is zero.
Stronger rain at the centre therefore lowers RE by construction. Among the intense events peak rain rises with
temperature (r = 0.63), because the selection threshold does. With peak rain held fixed, the difference for air
temperature disappears (0.2 [−3.4, 4.1]). This fits the explanation but does not prove it, because peak rain
and temperature are closely linked in a small sample.

## What this says about the hypothesis

The gap between the two methods in Figure 4, split into steps (percentage points per °C, RE on its correct scale):

| Step | Air temperature | Dew point |
|---|---|---|
| Event selection, all objects to common events | −1.8 [−4.5, 0.5] | −4.5 [−7.2, −2.0] |
| Giving both metrics the same temperature | −0.7 [−2.1, 0.6] | −0.6 [−1.8, 0.5] |
| Size definition, RA to RE | −3.0 [−5.6, −0.2] | −2.1 [−4.8, 0.7] |
| Event selection, common events to all rain fields | −0.2 [−2.3, 2.3] | 0.0 [−2.2, 2.3] |
| **Total gap** | **−5.8 [−8.6, −2.6]** | **−7.2 [−10.7, −3.9]** |
| Size of selection minus size of definition | −1.2 [−4.5, 2.8] | 2.4 [−1.5, 6.1] |

- **Dew point:** selection turns a positive object slope (+2.2) into a negative one (−2.3). Changing the size
  definition does not change the sign. This supports the hypothesis for the direction of the trend.
- **Air temperature:** the all-object slope is already near zero (−0.2), so there is no clear reversal to
  explain, and the definition step is at least as large as the selection step.
- **Intensity selection matters in both cases.** Keeping only intense common events moves RA by −2.5 to −3.1 and
  RE by −5.3 to −5.6 points per °C.

A fair statement at this stage is that selection, including selection by intensity, sets whether a negative
trend appears, and size definition affects how strong it is.

## Points in the published analysis to check

1. **Figure 4 uses √RE.** The 2024 code applies ln(√x) to both sizes. That is right for area but halves the RE
   slopes. The correct point-based values are −5.8 (Tair) and −4.9 (Tdew) in panel (a), and −5.6 and −4.9 in
   panel (b). The bars show −2.95, −2.48, −2.84 and −2.47. Figure 2 uses RE itself, so the two figures are on different scales.
2. **Figures 4b and 7a show different samples.** Figure 4b has the 115 to 118 intense events, Figure 7a has 1449.
3. **Figure 7a leaves out 119 events** (RE of 1 to 2 km centred on stations 14 and 6). I found no mention of this
   in the text. Including them does not change the conclusions on RE/RA, but RE then declines weakly with air
   temperature: −1.1 [−2.2, 0.0] % per °C, p = 0.05. That is still far from the −5.6 of the intense events.
4. **The correlation in Figure 7a is significant.** The text says it is not.
5. **The paired object may be the wrong one.** The text says the object contains the central station. The code takes
   the largest object in the radar view. In 371 of 1449 events (26%) the station lies beyond the object's longest
   half-axis, so it is probably outside. RE and √A correlate at 0.34 in the other events and at −0.05 in these.
   (An earlier version of this report gave 45%, because it used the published axis order described in point 7.)
6. **Figure 4b gives the two metrics different temperatures:** the gauge nearest the object for area, the central
   gauge for RE. They differ by 2.0 °C (Tair) and 1.6 °C (Tdew) on average.
7. **Storm-to-gauge distances cross the two axes.** The published code compares the east-west position of the storm with
   the north-south position of the gauge, so the nearest gauge, its distance and its temperature are often wrong.

The numbers in this report describe the published tables. The corrected tables and figures are described in the main README.

## Methods and limits

- Events less than 24 hours apart count as one storm system (676 systems among the 1449 events). Splitting at 6, 12
  or 48 hours gives the same conclusions.
- The RE/RA results for all events also hold with other temperature assignments, without very small RE, with objects within 30 km
  of a gauge, and with a rank-based slope. Adjusting for season gives −0.8 [−2.2, 0.7] for air temperature.
- In the intense subset the results are less stable. With the temperature nearest the object, the dew point difference
  falls to −0.8 [−3.5, 2.5]. Without the events left out of Figure 7a, the air temperature difference is −2.7 [−5.4, 0.1].
- The choice of intense events is treated as fixed in the bootstrap, so the true uncertainty is somewhat larger.
- RE only uses gauges within 60 km of the centre, so it cannot follow the largest objects.

## Figure captions

**Figure 7 (revised).** (a, b) Effective radius against the square root of object area for the 1449 common events,
coloured by (a) air temperature and (b) dew point. The dashed line marks RE = RA. (c, d) ln(RE/RA) against the same
temperatures, with the linear fit and its 95% confidence band.

**Figure S1.** (a, b) ln(RE/RA) and (c, d) ln(RE) and ln(RA) against temperature. Points are means of ten equal-count
bins with 95% intervals, solid curves are LOWESS and dotted lines are linear fits. Few events lie beyond the outer bins.

**Figure S2.** (a) Temperature sensitivities of RE, RA and A and (b) the change of RE/RA, with 95% intervals.
