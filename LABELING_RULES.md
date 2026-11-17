# Labeling rules (tower fault dataset)

Label ONLY from what you can see in the pixels. Ignore file names, ids, folder names, web page titles
and search queries. If you are not confident, say `unclear`; dropping an image is always acceptable.

## Labels
- `fire`: visible flames, or smoke clearly coming from the tower, its antennas or its equipment cabinet/shelter.
  Fresh burn damage (charred, blackened, melted equipment with soot) also counts, but put `aftermath` in `subtype`.
  Clouds, fog, haze, sunset or orange sky are NOT fire.
- `rust_corrosion`: orange-brown corrosion clearly on steel (lattice members, bolts, nuts, plates, flanges, pipes,
  poles, mounts), with corrosion texture: scaling, pitting, streaks or flaking with rust underneath.
  Red, orange or brown PAINT is not rust. Close-ups of rusty steel structural parts count even if the whole tower is not visible.
- `structural_failure`: tower or mast collapsed, fallen, toppled, folded, clearly bent or buckled, clearly leaning,
  or broken apart (this includes concrete towers with broken walls or exposed rebar).
- `coating_peeling`: paint or zinc coating flaking or chipped off, exposing bare grey metal, with little or no rust.
- `clean`: a telecom/radio/TV tower, mast, monopole or rooftop antenna is visible well enough to judge, and no fault
  is visible. Sky colour does not matter: blue sky, clouds, storm, sunset, night all stay `clean` if the structure is fine.
- `unclear`: you cannot decide confidently.
- `reject`: not a real photograph (3D render, AI-generated look, illustration, diagram), collage or multi-panel image,
  large text/watermark over the structure, or the main subject is not a tower or steel structural part
  (e.g. cars, ships, tools, people as main subject).

If two faults appear, pick the dominant one and mention the other in `reason`.

## Output fields
`id`, `label`, `subtype` (free text, e.g. `aftermath`, `bent`, `concrete`, `bolts`, or empty),
`confidence` (`high`/`medium`/`low`), `view` (`closeup` or `distant`),
`sky` (`clear_blue`, `clouds`, `overcast`, `sunset_orange`, `night`, `storm`, `none`),
`reason` (one sentence naming the visible evidence).
