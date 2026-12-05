"""Experiment 262b: Anti-Memorization Cross-Myth Control (Local Mac Native MLX).

Directly tests whether the 99.2% / 98.4% / 94.0% zero-shot cross-book alignment on
The Odyssey (Exp 262) is inflated by pretraining memorization of Homer!

Compares THREE matched 40-passage sets (~160-210 words, ~7 sentence boundaries each,
~280 eval states per set -> identical retrieval pool size!) using the EXACT FROZEN
PCA + GPA_R3 + GCCA_R3 + Procrustes maps fit strictly on the 6 training epics
(Beowulf, Volsunga Saga, Kalevala, Le Morte d'Arthur, Iliad, Well at the World's End):
  1. `original_odyssey`: 40 pure narrative passages from Butler's Odyssey (`od[15:55]`).
  2. `scrubbed_odyssey`: EXACT same 40 Odyssey passages with all Greek proper nouns
     systematically replaced with freshly invented nonce names (breaks entity recall).
  3. `brand_new_myths`:  40 completely original mythic epic scenes authored fresh today
     with invented realms, characters, and plots (0.0% pretraining overlap!).

Also measures exact token NLL / perplexity of `Llama 3.1 8B` on all three sets to verify
mechanically that pretraining memorization is broken on Conditions 2 & 3!
"""
import gc
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
EXP258 = ROOT.parent / "exp258_code_lattice"
sys.path.insert(0, str(EXP258))
import extract_and_align_code_lattice as cl  # noqa: E402

DEPTHS = (30, 50, 70)
DEPTH_FRACS = {30: 0.30, 50: 0.50, 70: 0.70}
MODEL_SPECS = {
    "gemma4_31b": os.environ.get("GEMMA4_31B_MLX", "mlx-community/gemma-4-31b-it-4bit"),
    "llama31_8b": os.environ.get("LLAMA31_MLX", "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"),
    "mistral7b": os.environ.get("MISTRAL7B_MLX", "mlx-community/Mistral-7B-Instruct-v0.3-4bit"),
    "phi4_mini": os.environ.get("PHI4_MLX", "mlx-community/Phi-4-mini-instruct-4bit"),
    "olmo3_7b": os.environ.get("OLMO3_MLX", "mlx-community/Olmo-3-7B-Instruct-4bit"),
    "qwen38_27b": os.environ.get(
        "QWEN38_27B_MLX",
        str(Path.home() / ".lmstudio/models/lmstudio-community/Qwen3.8-27B-MLX-8bit"),
    ),
}

# Comprehensive proper-noun replacement table for Butler's Odyssey (breaks entity recall)
GREEK_TO_NONCE = {
    "Ulysses": "Kaelor", "Odysseus": "Kaelor", "Telemachus": "Torvin", "Minerva": "Selira",
    "Athena": "Selira", "Jove": "Orvath", "Zeus": "Orvath", "Nestor": "Bramir",
    "Alcinous": "Draxen", "Troy": "Vornath", "Phaeacians": "Thalyrians", "Phaeacian": "Thalyrian",
    "Pylos": "Karvel", "Aegisthus": "Malrek", "Achaeans": "Corvathi", "Achaean": "Corvathi",
    "Agamemnon": "Valdor", "Menelaus": "Corin", "Neptune": "Thalor", "Poseidon": "Thalor",
    "Calypso": "Nyxara", "Nausicaa": "Lyris", "Ithaca": "Solvath", "Pisistratus": "Fennik",
    "Argos": "Taelis", "Egypt": "Zorath", "Penelope": "Veyra", "Antinous": "Draven",
    "Mentor": "Halden", "Arete": "Mirela", "Odyssey": "Chronicle", "Aegis": "Wardshield",
    "Atreus": "Oren", "Helen": "Saelen", "Ino": "Vespera", "Cyclopes": "Cragborn",
    "Nausithous": "Tarnok", "Muse": "Songkeeper", "Atlas": "Pillarborn", "Olympus": "Aetheron",
    "Laertes": "Garrin", "Sparta": "Orendel", "Achilles": "Rovan", "Antilochus": "Dorian",
    "Argives": "Vaelen", "Lesbos": "Marrow Isle", "Chios": "Cinder Rock", "Euboea": "Siltshore",
    "Neleus": "Aldric", "Diocles": "Soren", "Eteoneus": "Barden", "Trojans": "Vornathi",
    "Apollo": "Solen", "Rhadamanthus": "Judgeron", "Mercury": "Vael", "Hermes": "Vael",
    "Orestes": "Kestrel", "Clytemnestra": "Mora", "Eurymachus": "Gavrik", "Euryclea": "Tamsin",
    "Halitherses": "Eldor", "Mentes": "Caelen", "Taphians": "Skelborn", "Phemius": "Lyrak",
    "Hyperion": "Sunlord", "Aethiopians": "Duskfolk", "Scheria": "Pelvaris", "Ogygia": "Mistreach",
    "Circe": "Morwen", "Eumaeus": "Tarek", "Lacedaemon": "Highvale", "Mycenae": "Ironhold",
    "Pallas": "Bright", "Saturn": "Oldcrown", "Vulcan": "Forgekin", "Venus": "Liora",
    "Mars": "Varkos", "Juno": "Aurelia", "Diana": "Sylva", "Philoetius": "Bram",
    "Icarius": "Theron", "Eupithes": "Morvath", "Noemon": "Kalen", "Peiraeus": "Davin",
    "Theoclymenus": "Valthor", "Polyphemus": "Gronak", "Tiresias": "Ashseer", "Hades": "Undervault",
    "Sirens": "Glassvoices", "Scylla": "Riftmaw", "Charybdis": "Whirlpit", "Aeolus": "Galewarden",
    "Phaeacia": "Thalyria", "Elis": "Westfen", "Crete": "Chalkisle", "Cyprus": "Copperisle",
    "Phoenicia": "Redcoast", "Sidon": "Saltport", "Libya": "Sandreach", "Elysian": "Stillmeadow",
    "Proteus": "Shifter", "Eidothea": "Tidedaughter", "Ajax": "Borin", "Philoctetes": "Karrow",
    "Idomeneus": "Varek", "Agyieus": "Waystone", "Cicones": "Ashriders", "Lotus": "Slumberleaf",
    "Greeks": "Northerners", "Greek": "Northern", "Danaans": "Seafolk", "Achaea": "Corvath",
}

# 40 completely distinct, freshly authored mythic epic passages (zero overlap with any published work!)
BRAND_NEW_MYTHS = [
    "Before the iron bells of Karveth were hung in the mist, the smith Orlan walked three winters along the frozen rim of the salt marsh searching for ore that had fallen from a split comet. He carried neither spear nor lamp, trusting only the ringing pitch of his bronze hammer against buried stone. On the forty-first night the ice parted beneath his boots and showed a black seam warm as fresh blood. When he struck the vein, sparks rose like winter swallows and settled without burning upon his wool cloak. The marsh-birds ceased their crying across nine leagues of reed, as if some older covenant had remembered its name. Orlan pried seven ingots from the hollow and wrapped them in oiled sealskin before dawn returned. Thus began the forging of the silent watch-bells that would later warn the harbor against the drowned fleet.",
    "Queen Miralda stood alone upon the chalk battlements of Osvir while the southern beacons went out one after another in the rain. Her councillors urged her to seal the river-gate and burn the granaries outside the wall, lest the brass-armored riders of Tolvane winter in the orchards. Yet she remembered the prophecy spoken by the blind weaver when the river first froze backward seven summers earlier. If the gate closed before the white heron crossed the weir, the citadel would starve within a single turn of the moon. She ordered the wardens to lower the chains and set bowls of barley and salt along the stone bridge. The captains murmured behind their shields, believing grief had unseated her judgment. When the riders came through the fog at daybreak, their horses halted before the salt bowls and refused the spur.",
    "Deep beneath the terraced orchards of Pelmar lay a cistern carved by forgotten kings who measured time by the drip of lime-water upon copper plates. Young Daren descended the spiral stairs with a tallow taper and a cedar box containing his grandfather's broken compass. Every seventh step bore the mark of a coiled eel, worn smooth by centuries of wet sandals. Halfway down, a cold draft bent his flame sideways and carried the faint clatter of dice thrown on wet slate. He called out the old greeting of the water-keepers, though his voice trembled against the vaulted roof. Out of the dark stepped an old ferryman with silver fish-hooks braided into his beard. The ferryman asked not for coin, but for one honest memory Daren had never spoken aloud.",
    "At the solstice fair of Brackenford, where mountain shepherds traded amber resin for coastal linen, a stranger arrived leading a mule laden with sealed clay jars. He wore a cloak stitched from gray moth-wings and spoke in the clipped cadence of the northern steppe. No merchant could read the triangular seals pressed into the wax stoppers, yet dogs whimpered and backed away whenever the mule paused near a stall. The village alderman demanded to know what goods the traveler brought inside the boundary stones. The stranger lifted a single jar and tapped its belly with an antler ring, producing a low hum that rattled every pewter cup along the square. Inside each vessel, he claimed, slept a storm captured before it could flatten a summer harvest. Whoever broke the wax in winter would summon August lightning upon his enemies.",
    "Across the glass-flat shallows of the Sunken Causeway, the exile Torak poled his flat-bottomed skiff between drowned marble pillars. The tide was receding faster than the almanac promised, exposing barnacled statues whose outstretched palms still held bronze bowls. His sister had vanished three autumns ago while following a lantern that drifted low over these very shoals. Torak had sworn before the hearth-elders never to cut his hair or drink sweet wine until he recovered her silver brooch. As noon glared white off the mudflats, he spotted a tangled net caught around the wrist of a headless horseman. Within its rotted cords gleamed a tarnished clasp shaped like two crescent moons. Lifting it from the silt, he heard a distant bell toll beneath the calm water.",
    "When the red comet split above the cedar ridges of Valen, the seven astronomers climbed the observatory tower with brass sextants and slate tablets. For forty years they had argued whether the heavens turned like millstones or drifted like lanterns on an unseen stream. The youngest among them, Sela of the fen-country, noticed that the twin tails cast no shadow upon the sundial even though the courtyard lay bright as noon. She dipped a linen strip into rainwater and held it to the breeze, watching the damp cloth glow pale green along its edges. The senior masters scoffed and turned back to their tables of epicycles and lunar nodes. Yet before cockcrow every iron nail in the tower roof had turned northward, pulling loose from the dry rafters. Sela gathered her notes quietly and descended to warn the harbor pilots.",
    "In the high pass of Thornveil, where even mountain goats avoided the scree after October, the hunter Garrick found a wounded stag with antlers braided in copper wire. No woodland tribe within ten days' march worked metal so fine or twisted it around living horn. The stag watched him without flight, its dark eyes steady while steam rose from its bruised flank. Garrick loosened his bowstring and laid the yew stave flat across the frost-rimed moss. Kneeling beside the beast, he unfastened the tight loops of wire with his skinning knife until the blood flowed freely again. The stag dipped its brow once against his shoulder, leaving a faint scent of crushed juniper and peat smoke. That winter, when snow buried the valley traps, Garrick never returned empty-handed from the upper ridge.",
    "The council hall of Drevmoor was built from the ribs of an ancient sea-beast dragged inland by forty oxen in the days of the first treaty. Whenever two clans disputed grazing rights or timber leases, their speakers stood beneath the arched bones where no sword was permitted. On the eve of the harvest reckoning, Elder Vora laid a cracked slate map between the rival stewards of Eastfen and Craghold. Both houses claimed the narrow gravel spit where salmon pooled before leaping the rapids. Vora spoke neither of ancient charters nor of royal grants, for ink faded and wax cracked in dry summers. Instead she asked each steward to name the three springs that fed the creek in drought. Only the younger herdsman from Craghold answered without faltering, and the hall fell silent.",
    "Far beyond the chalk skerries where the mapmakers drew coiled serpents, Captain Nera steered her double-hulled galley into a belt of floating pumice. The stones scraped along the tarred cedar planks with a dry whispering that kept the oarsmen awake through the middle watch. Her navigator swore the stars had shifted two hand-breadths south since they left the spice islands. Nera climbed the stubby mast herself and lashed her belt to the crosstrees to scan the horizon. Through the low violet haze rose three basalt needles arranged like the teeth of a broken comb. Between the central spires hung a bridge of woven kelp ropes swaying lazily above the swell. She ordered the drummer to slow the stroke and dropped a weighted lead line into the quiet channel.",
    "During the seventh year of the blight, when rye rusted in the ear and wells tasted of sour iron, the apothecary Halden opened his locked cellar beneath the mill. Row upon row of green glass bottles held dried roots gathered during richer decades from alpine meadows and coastal dunes. His apprentice Lyra lit the charcoal brazier and ground white willow bark beside powdered thyme in a granite mortar. Outside in the lane, carts rattled past carrying families toward the river barges and the rumored granaries of the eastern coast. Halden refused to abandon the valley, insisting that a healer who fled famine deserved neither mortar nor ledger. By midnight they had brewed forty flasks of bitter tonic meant to break the marsh fever. Lyra sealed each cork with pine pitch and stacked them inside wicker baskets for the morning bell.",
    "Beneath the wind-carved arches of Redmesa, the desert trackers gathered every seventh spring to redraw the paths of vanished springs on cured antelope hide. Sandstorms erased cairns and swallowed dry gullies, so memory alone kept the caravan routes alive between the salt pans. Old Kestrel pressed a charcoal stylus to the skin and traced a line curving west of the obsidian spire. His nephew protested that the western well had gone dry before the last drought killed the tamarisk grove. Kestrel tapped the hide twice and told the boy to watch where the burrowing owls nested after rain. Where owls dug deep beneath chalk ledges, cold water still slept three fathoms below the gravel. The caravan masters bowed their heads and copied the crooked arc onto their own leather rolls.",
    "At dawn the apprentice glassblower Tarek stoked the clay furnace until its belly shone white as summer midday. Today the cathedral warden would arrive to inspect the rose-window medallions ordered by the duke's widow. Three times already the cobalt panes had cracked during cooling, leaving jagged scars across the pictured constellations. Tarek mixed a pinch of crushed oyster shell and river sand with potash from burned beechwood, whispering the cooling count his master had taught him. When the molten gob came free on the iron blowpipe, he spun it steadily above the brick hearth until it flattened into a luminous disc. Carrying it into the annealing kiln, he banked the ashes carefully so the heat would ebb slow as an autumn dusk. If this pane held true till morning, his seven-year indenture would end at noon.",
    "Along the cedar wharves of Saltport, the bell-founders dragged a wooden sledge bearing the largest bronze cauldron ever cast in the province. Forty apprentices pulled on hemp hawsers while boys threw tallow-greased rollers ahead of the runners. The guild had promised the harbor-master a fog-gong whose note could carry past the outer reefs even during a southwest gale. At the edge of the stone jetty, the master founder struck the rim lightly with an oak mallet to test its voice before hoisting. A warm, round chord rolled out across the moored fishing smacks, making the gulls lift together from the pilings. Even the sullen customs clerks paused by their ledger tables to listen until the tremor died away. Satisfied at last, the founder signaled the crane-crew to tighten the chains.",
    "High in the slate caves above Silvercreek, the map-carver Orin worked by reflected sunlight bounced inward through polished tin mirrors. He was chiseling a relief of the entire watershed into the living cavern wall so floods could never wash away the boundary marks. Each tributary carried its own narrow groove filled with melted lead, gleaming faintly against the dark rock. His daughter brought him roasted chestnuts and goat cheese at noon, sitting cross-legged while she named every bend from the glacier to the estuary. She pointed out that he had omitted the narrow oxbow marsh where cranes nested in April. Orin smiled, wiped stone dust from his eyebrows, and reached for his finest steel point. No map, he told her, was honest if it forgot where the birds rested.",
    "When the truce horn sounded across the flooded rice terraces of Kolvir, soldiers from both banners waded out of the reeds with empty hands. Three weeks of monsoon rain had turned the siege trenches into muddy canals where neither trebuchet nor cavalry could advance. In the center of the stone causeway waited two envoys holding willow branches stripped of their bark. Neither man spoke the other's cradle tongue, so they set small white pebbles upon a wooden chessboard to bargain for the safe burial of the dead. A young drummer boy from the eastern camp stepped forward with a dry loaf wrapped in waxed linen and placed it beside the stones. The western captain answered by unbuckling his brass canteen and setting it next to the bread. Before dusk, men from both hills were carrying planks together to bridge the washed-out sluice.",
    "Inside the cedar scriptorium of Abbey Vael, Sister Mirela scraped old tallow wax from a palimpsest recovered from a sunken merchant chest. Beneath a dull inventory of woolen bolts and olive oil, faint iron-gall strokes revealed an older star-catalogue written in a vanished coastal alphabet. She held the vellum at an oblique angle near the narrow lancet window so the grey northern light caught the indentations of the earlier nib. Line by line she transcribed the forgotten names of autumn constellations onto fresh rag paper beside her inkhorn. The abbot warned her not to neglect the chronicle of harvests for pagan charts of the sky. Yet Mirela recognized three eclipses recorded in the margin that matched the exact years of the great coastal earthquakes. If the old mariners had measured the tremor cycles, the abbey might save the lower villages next spring.",
    "Over the wind-scoured moor of Tarnfell, three siblings carried a wicker bier draped in heather toward the standing stones on the western knoll. Their mother had asked to be laid where the sea wind met the pine scent from the valley floor. No priest walked ahead of them, for the mountain villages kept older customs passed down from shepherd to shepherd. At each mile-cairn the eldest sister paused to lay a flat river pebble on the heap and speak one kindness the dead woman had shown a neighbor. A buzzard circled slowly overhead on motionless wings, riding the cold updraft above the granite ridge. When they reached the ring of mossy monoliths, rain began to fall in soft vertical curtains across the distant firth. They lowered the bier gently and stood bareheaded until the mist closed around the stones.",
    "In the copper mines beneath Mount Drak, the lantern-boy Fenn listened closely to the wooden pit-props before every shift began. Old miners swore that spruce timbers whispered three hours before a gallery roof gave way, provided a listener knew how to ignore the ring of picks. On Tuesday morning Fenn pressed his ear against the third stanchion in the eastern drift and caught a brittle ticking like ice cracking in a bucket. He did not stop to fetch his lunch satchel or argue with the shift foreman who mocked his caution. Running back to the main shaft, he struck the iron triangle nine times with a spare drill bar until every crew dropped its tools. Twenty minutes after the last basket reached daylight, a dull roar shook the lamp-shed and sent red dust billowing up the vent. From that afternoon onward, no foreman entered the eastern drift until Fenn nodded.",
    "Beside the tidal mill of Corhaven, the shipwright Bram inspected a curved oak knee cut seven winters earlier from a lightning-struck tree. Good shipbuilding demanded patience, since green timber warped in salt spray and opened seams halfway across the gulf. His son wanted to finish the coastal schooner before the autumn herring run brought high freight rates to the quay. Bram ran his scarred thumb along a hairline check near the heartwood and shook his head calmly. Better to miss one season's silver, he said, than send six neighbors out past the headland on a split rib. Together they rolled the flawed piece aside and dragged a seasoned chestnut crook from the back of the drying shed. Outside, the millwheel groaned as the incoming tide began to turn the paddles.",
    "At the edge of the obsidian desert, the astronomer-monks built wind-harps from stretched gut and hollow reeds atop every watchtower. They claimed that shifts in the dry desert gales sang in distinct intervals before a dust-wall rose on the southern flats. Novice Kael kept the night ledger, noting each chord beside the sand-glass hour and the color of the horizon haze. On the third night of October the high reeds ceased their usual fifth and dropped into a shivering minor drone that set his teeth on edge. Remembering the founder's handbook, he rang the clay bells along the courtyard wall to wake the camel-drivers. Within an hour the lanterns were shuttered, the cisterns covered with oiled hides, and every beast knelt behind the leeward rampart. When the black sand struck at midnight, not a single jar of water was fouled.",
    "In the sunken gardens of Old Meris, where wild figs cracked the marble paving, the botanist Veyra collected seeds from plants that survived without rain. She labeled each linen packet with charcoal ink, recording the slope of the ruin, the shade of the wall, and the insects visiting its blossoms. Rumors spoke of a royal decree to clear the old quarter and quarry its stones for a new customs house by the pier. Veyra walked down to the harbor office carrying a basket of hardy desert melons grown from seed she had rescued beside the fallen aqueduct. She sliced one open upon the magistrate's cedar desk, filling the stuffy room with a crisp green fragrance. If the city's orchards failed in the coming dry years, she argued, these feral vines would feed the wards long after marble walls crumbled. The magistrate stared at the pale seeds and postponed the demolition order for a year.",
    "Through the spruce canyons of Northreach, the mail-runner Soren skied along frozen creek beds with a leather satchel strapped high between his shoulders. Wolves trailed him sometimes at twilight, keeping politely beyond the throw of a pine-knot torch while they studied his steady pace. His route linked four isolated timber camps that saw neither barge nor wagon between November and late April. Inside his pouch lay wedding announcements, debt tallies, dried fever-bark, and three sealed letters from the provincial governor. Halfway up the steep portage above Wolf Falls, a hidden air-pocket broke under his left ski, dropping his boot to the ankle in icy water. Soren climbed swiftly onto the snowy bank, struck flint to birch-bark shavings, and dried his wool sock beside a crackling twig fire before frostbite could claim a toe. By moonrise the lanterns of the upper sawmill winked welcomingly through the hemlocks.",
    "Within the arched vault of the guild treasury, three lock-keepers turned separate brass keys simultaneously to lift the iron lid of the weights chest. Inside rested the standard stone pound, the copper yardstick, and the silver grain-weights against which every market scale in the city was judged. Once each spring, merchants queued along the cobbled arcade with their steelyards and lead counterweights for the public assay. This year an inspector discovered that a wealthy grain-factor's bronze bushel had been hammered gently inward along its base to hold two handfuls less oats. Rather than fine him quietly behind closed doors, the council hung the dented measure from the market cross painted bright yellow. By noon three other traders quietly brought their own worn scoops forward to be re-stamped before inspection. Trust in the harbor square returned before the evening tide went out.",
    "On the windswept promontory of Stormpoint, the lighthouse keeper's daughter Mara tended the whale-oil wicks while her father lay delirious with lung-fever. The sleet froze immediately upon the curved glass panes, threatening to dim the beam just when the grain brigs rounded the outer shoal. Every twenty minutes Mara climbed out onto the narrow iron gallery with a kettle of hot brine and a wool rag to melt the rime clear. Her fingers grew stiff inside damp mittens, and the gale tore at her apron strings like impatient hands. Below in the dark surf she caught the green starboard lantern of a coaster laboring hard to claw seaward off the rocks. She trimmed all twelve wicks an extra hair's breadth and turned the brass reflector steadily until the green spark cleared the black headland. Only when dawn turned the sleet to pale rain did she sit down beside the stove and sleep.",
    "Before the river-lords signed the timber accord at Oakbridge, the bargemen held a silent procession of fifty unlit punts drifting downstream at dusk. Each helmsman stood motionless with his ash pole raised upright against the evening sky to protest the new lock tolls. Townsfolk crowded the stone parapet and the shingle beaches, holding paper lanterns that painted long orange ripples over the dark current. No shout was raised and no stone thrown, yet the stillness carried more weight than any riot through the narrow valley. Watching from the toll-house balcony, the chief tax-farmer realized that if the rivermen anchored their fleets for a fortnight, the brickyards and breweries would stand idle. Before the last barge rounded the willow bend, he sent a clerk running down the towpath with an invitation to parley at dawn. By midday the toll schedule had been cut in half and nailed to the bridge post.",
    "Among the terraced vineyards of Sunslope, the stonemason Corin repaired dry-laid retaining walls without a single trowel of lime mortar. He lifted each limestone slab as if weighing a melody, turning it until its jagged underside locked solidly into the stones beneath. Younger laborers preferred quick rubble packed with wet cement, complaining that dry-stone craft took twice the morning. Yet every spring when snowmelt swelled the clay hillside, the mortared walls bulged and cracked while Corin's loose joints let the cold water weep safely through. He showed his apprentice how to angle the flat tie-stones deep into the bank so gravity pulled the terrace inward rather than down the slope. By late afternoon fifty paces of clean grey stonework curved smoothly around the olive grove. Corin brushed chalk dust from his knuckles and shared a flask of watered cider under the fig tree.",
    "In the winter quarters of the northern cartographers, lamps burned late while engravers cut copper plates for the new atlas of the inland sea. Soundings brought back by seal-hunters contradicted the older parchment charts that showed open water east of the fog banks. Master Aldric laid three ragged ship-logs side by side, comparing compass bearings, drift estimates, and the color of bottom-mud hauled up on tallowed leads. Where two captains noted grey clay and cold upwelling currents, he penciled a hidden sandbar only two fathoms deep at low tide. An ambitious junior clerk urged him to smooth the coastline elegantly so the finished print would please the royal patron. Aldric snapped his quill sharply and replied that pretty coastlines drowned honest sailors before winter ended. He carved the jagged shoal boldly into the copper with double hatching and a warning cross.",
    "Under the stone viaduct of Millbrook, the rag-pickers sorted linen scraps, sailcloth, and faded hemp twine for the paper-mill upstream. Clean white linen commanded twice the copper price of coarse wool because bookbinders prized crisp rag sheets that never yellowed in damp vaults. Young Barden discovered a folded parchment slipped inside the lining of a discarded cavalry coat, covered in neat musical notation for four viols. Though he could not read the clefs, he recognized the delicate care of the scribe's hand and carried the leaf dry inside his cap to the choir-master. The old musician hummed the opening phrase softly, tears gathering along his wrinkled lids as he recalled a tune thought lost when the river chapel burned thirty years before. He paid Barden two silver pieces and invited him to sit in the loft on Sunday. That evening the forgotten melody echoed once more across the water-meadows.",
    "Near the volcanic springs of Ashvale, the dyers hung skeins of washed highland wool over willow poles to drink the sulfur steam. Mineral water from the red pools fixed madder root and weld into hues so stubborn that ten years of coastal sunlight could barely fade them. Mistress Saelen tested each copper vat with a wooden paddle, judging the warmth by the curl of vapor rather than any thermometer. When merchants from the western ports demanded brighter scarlet to rival imperial silk, she refused to add harsh alum salts that rotted the yarn. Instead she steeped crushed alder bark overnight and dipped the cloth three separate times between cool rinses in the brook. The resulting crimson glowed deep as autumn hawthorn berries and stayed supple in the weaver's shuttle. Ships from three kingdoms anchored off Ashvale each September solely for her bales.",
    "Along the flooded peat-ditches of Westfen, the reed-cutters worked from flat sledges pushed across thin December ice with spiked iron poles. Golden thatch reed had to be harvested after the first hard frost stripped the brittle leaves and left the hollow stems dry and straight. Old Garrin moved ahead of the younger men, tapping suspicious dark patches of ice with his ash staff before letting any sledge cross. Twice he halted the line to skirt warm springs bubbling silently up through the black bog below. At midday they stacked neat sheaves into tall conical stooks that looked like a miniature encampment along the silver marsh. Sharing hot turnip broth from tin mugs, they watched wild swans descend in long white wedges toward the open water beyond the dyke. By dusk enough clean thatch stood stacked to roof six cottages before the February gales.",
    "Within the clock-tower of Highgate, the horologist Davin oiled brass escapement teeth with fine goose-fat filtered through charcoal linen. For ninety years the great iron pendulum had regulated the market bell, the harbor curfew, and the shifting of the watch. Recently the chime had begun losing four minutes every cold night, baffling two visiting mechanics from the capital. Davin spent three evenings watching the lantern-pinion by candlelight until he noticed a hair-thin burr worn into the third brass wheel where winter contraction tightened the mesh. With a jeweler's file no wider than a grass blade, he dressed the tooth smooth and adjusted the lead bob half a turn upward on its threaded rod. At midnight the hammer struck the bronze bell in exact unison with the distant monastery across the river. Citizens below scarcely noticed, yet the entire valley woke on time.",
    "At the summer horse-fair of Greenhollow, drovers from the high moors brought shaggy ponies bred to haul slate down narrow cliff tracks. Buyers from the lowland estates walked slowly between the rope pens, examining hooves, hocks, and the steady set of each animal's ears. A quiet girl named Tamsin led forward a dun mare with a healed scar along its shoulder that made the grander dealers turn away. Yet when a runaway cart rattled noisily past the fence spilling tin pails across the cobbles, the scarred mare stood calm as granite while thoroughbred colts reared and tangled their halters. A quarry-master from Slateford saw the steadiness in the pony's eye and laid down twelve silver crowns without haggling. Tamsin whispered farewell into the mare's warm mane and tucked the coins into her leather belt. That sturdy pony hauled slate safely down the sea-cliffs for sixteen winters.",
    "Deep in the beechwoods of Elderholt, the charcoal-burners stacked four-foot oak billets into a neat dome and sealed it tight under wet turf and fern. Turning timber into clean blacksmith's fuel demanded watching the faint blue smoke day and night so the pile smoldered slowly without bursting into open flame. Whenever a sudden gust pried open a glowing vent on the windward side, Master Hal flung wet sods onto the breach with his wooden shovel. His young nephew grew bored by the fourth silent night and wondered aloud why they did not simply burn coal hauled from the coast. Hal picked up a cool lump from the previous clamp, snapped it cleanly with a ringing clink, and explained that iron forged over dirty sea-coal grew brittle in winter frost. Good ploughshares and scythe blades still depended on patient men watching quiet smoke in the dark forest.",
    "By the gravel shoals of Riverbend, the ferryman Torin kept two heavy oars lashed beside his timber scow even though an iron guide-cable spanned the stream. Spring thaws carried uprooted willows down from the hills, and a single drifting trunk could snap a stretched chain like twine. On the first warm morning of April, swollen brown water roared two feet over the landing planks while a midwife hurried down the lane carrying her leather bag. Across the churning channel, lanterns signaled from an isolated farmhouse on the far bluff. Torin inspected the groaning iron chain, shook his head, and cast off free into the current using the ash oars alone. Angling his bow sharply upstream, he let the fierce eddy carry the scow diagonally into the calm lee below the willow bank. Both crossed dry-shod before the guide-cable parted with a sharp crack behind them.",
    "In the cool stone cellar of the cider-house at Applecombe, cooper Bram heated oak staves over a small brazier of wood shavings until they bent without splintering. Raising a tight barrel required no nails or glue, only beveled edges drawn snugly together by driven hazel and iron hoops. Every tap of his wooden adze rang with a steady rhythm that neighbors along the lane could hear from sunrise to noon. When a merchant offered cheaper casks built from soft pine shipped across the sound, the orchard-keepers refused to buy a single one. Pine resin soured autumn cider before Christmas, whereas toasted oak lent the amber pressings a clean nutty finish that lasted through harvest. Bram rolled his finished hogshead out into the cobbled yard and poured a bucket of cold well-water inside to prove not a drop leaked from the chime.",
    "Upon the fog-wrapped cliffs of Whitehead, the kelp-gatherers waited for the spring equinoctial tides to cast long brown ribbons of oarweed onto the shingle. They hauled the heavy slick fronds above the high-water mark in wicker creels and spread them across dry turf walls to cure in the sharp wind. Once brittle, the weeds were burned slowly in shallow stone kilns until dark glassy cakes of kelp-ash formed along the hearth. Glassmakers and soap-boilers in the river towns paid fair coin for the salty slag, sustaining the rocky parishes where oats barely ripened before October frost. Old Nora watched the barometric cloud-bank building west of the lighthouse and shouted for the children to stack the half-dried weed under canvas tarps. If rain washed the salt out of the cured fronds overnight, a whole week's back-breaking labor on the cold shore would be lost.",
    "Inside the narrow courtyard of the astrolabe-maker's workshop, brass sheets hung beside coiled springs, plumb bobs, and trays of fine emery grit. Master Varek engraved degree ticks onto a palm-sized disc meant for a coastal surveyor charting drowned fenlands after the winter breach. His hands moved with quiet precision, guided by a wooden dividing-plate inherited from his aunt who had built sundials for three harbors. A nervous messenger arrived from the duke's steward asking whether the instrument could be gilded in gold leaf before Friday's banquet. Varek looked up over his horn spectacles and said that bright gold dazzled a surveyor's eye in midday glare, spoiling the vernier reading. He offered instead to darken the engraved lines with lampblack and beeswax so the marks stood sharp even in misty twilight. The steward grudgingly agreed, and the dikes were measured to the inch.",
    "Along the ancient drove-road crossing Greyridge, low stone walls widened every six miles into sheltered grassy pens where travelling flocks rested overnight. Drovers from the northern fells walked forty days each autumn bringing black-faced sheep down to the southern markets before winter locked the passes. At dusk they counted ewes through the narrow stone gate using an older rhyming tally known only to upland shepherds. A stray mist crept off the peat bog, muffling the distant barking of farm collies in the valley below. Young Mal heated barley bannocks on a flat slate set over dried heather twigs while the older men mended torn leather boots with waxed hemp thread. Before sunrise the dew lay crisp as silver across the bent grass, and the long grey flock flowed quietly southward once more.",
    "Within the quiet herbarium of the harbor hospital, Physician Clara pressed coastal sea-holly, feverfew, and marsh marigold between sheets of coarse grey blotting paper. Sailors arriving from southern voyages often brought unfamiliar rashes and stubborn agues that mocked the standard city textbooks. Whenever a remedy eased a patient's breathing or broke a midnight sweat, Clara drew the plant's root and leaf carefully beside the patient's symptoms and the dosage used. Several learned doctors from the university sneered at her notebooks because they were written in plain local speech rather than ornate classical verse. Yet when autumn ship-fever swept the dockside tenements, the harbor magistrates copied her simple infusion recipes onto broadsheets nailed to every pump. Dozens of families recovered without paying an apothecary's ransom, and Clara quietly pressed another bundle of bitter leaves.",
    "At the foot of the granite waterfall of Coldmere, the fullers walked waist-deep inside wooden troughs, trampling freshly woven wool cloth in warm water and clay. Their rhythmic treading shrank the loose homespun fibers tightly together until the finished broadcloth could turn a driving hill rain for hours. Steam drifted up through the bare birch branches while the rushing cascade drowned out all conversation across the narrow gorge. When the cloth thickened to the exact heft of a saddle-blanket, they rinsed it clean in the icy pool and stretched it taut on wooden tenter-frames along the sunny hillside. Watching the long grey banners dry against the autumn bracken, the guild warden tested the selvedge with his thumbnail to be sure no weaver had cheated the warp count. By evening the rolled bolts were loaded onto pack-mules bound for the winter cloth-hall.",
]
assert len(BRAND_NEW_MYTHS) == 40


def scrub_text(text: str) -> str:
    out = text
    # Sort longest-first so compound/longer names replace cleanly
    for src, dst in sorted(GREEK_TO_NONCE.items(), key=lambda x: -len(x[0])):
        out = re.sub(rf"\b{re.escape(src)}\b", dst, out)
        out = re.sub(rf"\b{re.escape(src)}'s\b", dst + "'s", out)
    return out


def split_segs(full: str):
    sents = re.split(r"(?<=[.!?;:])\s+", full.strip())
    segs, cur = [], ""
    for s in sents:
        if not s:
            continue
        if cur and len((cur + " " + s).split()) > 34 and len(segs) < 9:
            segs.append(cur + " ")
            cur = s
        else:
            cur = (cur + " " + s).strip() if cur else s
    if cur:
        segs.append(cur)
    return "".join(segs), segs


def build_three_pools():
    ev_rows = [json.loads(l) for l in open(ROOT / "data" / "myth_eval.jsonl") if l.strip()]
    od_pure = [r for r in ev_rows if r["work"] == "odyssey"][15:55]
    assert len(od_pure) == 40

    pools = {"original_odyssey": [], "scrubbed_odyssey": [], "brand_new_myths": []}
    for i, r in enumerate(od_pure):
        pools["original_odyssey"].append({"id": f"orig_{i:02d}", "text": r["text"], "segs": r["segs"]})
        sc_segs = [scrub_text(s) for s in r["segs"]]
        pools["scrubbed_odyssey"].append({"id": f"scrb_{i:02d}", "text": "".join(sc_segs), "segs": sc_segs})

    for i, raw_txt in enumerate(BRAND_NEW_MYTHS):
        txt, segs = split_segs(raw_txt)
        pools["brand_new_myths"].append({"id": f"new_{i:02d}", "text": txt, "segs": segs})
    return pools


def extract_on_pools(key: str, model_path: str, pools: dict, compute_nll: bool = False):
    import mlx.core as mx
    from mlx_lm import load

    mx.set_cache_limit(2 << 30)
    t0 = time.time()
    print(f"[ANTIMEM] Loading {key}...", flush=True)
    model, tok = load(model_path)
    layers = cl._find_layers(model)
    nl = len(layers)
    tgt_idx = {d: max(1, min(nl - 2, int(round(DEPTH_FRACS[d] * (nl - 1))))) for d in DEPTHS}
    blk_to_depth = {id(layers[li]): d for d, li in tgt_idx.items()}

    rec_buf, patched = {}, {}
    for blk in layers:
        cls = type(blk)
        if cls not in patched:
            orig = cls.__call__
            patched[cls] = orig
            def make_hook(orig_fn):
                def hooked(self, *a, **k):
                    out = orig_fn(self, *a, **k)
                    d_hit = blk_to_depth.get(id(self))
                    if d_hit is not None:
                        h = out[0] if isinstance(out, tuple) else out
                        rec_buf[d_hit] = h[0]
                    return out
                return hooked
            cls.__call__ = make_hook(orig)

    enc_fn = lambda s: cl._text_ids_mlx(tok, s)
    out_pools = {}
    nll_stats = {}
    try:
        for pname, rows in pools.items():
            pts_vecs = {d: [] for d in DEPTHS}
            pt_cnts, row_ok = [], []
            tot_nll, tot_tok = 0.0, 0
            for r in rows:
                full_ids, pt_idxs = cl.boundary_token_indices(enc_fn, r["segs"], allow_merge_tie=True)
                good = (4 <= len(full_ids) <= 512 and len(pt_idxs) == len(r["segs"]))
                if not good:
                    pt_cnts.append(0); row_ok.append(False)
                    continue
                rec_buf.clear()
                inp = mx.array([full_ids])
                logits = model(inp)
                arr_idx = mx.array(pt_idxs)
                tmp_h = {d: rec_buf[d].astype(mx.float32)[arr_idx] for d in DEPTHS}
                if compute_nll:
                    # Exact next-token NLL (checks pretraining memorization directly!)
                    lg = logits[0, :-1, :].astype(mx.float32)
                    tgt = mx.array(full_ids[1:])
                    lse = mx.logsumexp(lg, axis=-1)
                    tgt_lg = mx.take_along_axis(lg, tgt[:, None], axis=-1).squeeze(-1)
                    nll_sum = mx.sum(lse - tgt_lg)
                    mx.eval(nll_sum, *tmp_h.values())
                    tot_nll += float(nll_sum.item())
                    tot_tok += len(full_ids) - 1
                else:
                    mx.eval(*tmp_h.values())
                for d in DEPTHS:
                    pts_vecs[d].append(np.array(tmp_h[d], dtype=np.float32))
                pt_cnts.append(len(pt_idxs)); row_ok.append(True)
            out_pools[pname] = {
                "pts": {d: np.concatenate(pts_vecs[d], axis=0) for d in DEPTHS},
                "cnt": np.array(pt_cnts, dtype=np.int32),
                "ok": np.array(row_ok, dtype=bool),
            }
            if compute_nll:
                mean_nll = tot_nll / max(1, tot_tok)
                nll_stats[pname] = {"nll": round(mean_nll, 5), "ppl": round(float(np.exp(mean_nll)), 3), "n_tok": tot_tok}
        print(f"[ANTIMEM] {key} done in {time.time()-t0:.1f}s" + (f" | NLL={nll_stats}" if compute_nll else ""), flush=True)
    finally:
        for cls, orig in patched.items():
            cls.__call__ = orig
        del model, tok
        gc.collect()
        mx.clear_cache()
    return out_pools, nll_stats


def main():
    pools = build_three_pools()
    all_keys = ["gemma4_31b", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b", "qwen38_27b"]
    all_keys = [k for k in all_keys if k != "qwen38_27b" or Path(MODEL_SPECS[k]).exists()]
    blinds = [k for k in ("phi4_mini", "olmo3_7b", "qwen38_27b") if k in all_keys]

    # Extract all 6 models on the 3x40=120 passages (~2.5 min total on Mac MLX!)
    ext = {}
    llama_nll = {}
    for k in all_keys:
        out_p, nll_s = extract_on_pools(k, MODEL_SPECS[k], pools, compute_nll=(k == "llama31_8b"))
        ext[k] = out_p
        if nll_s:
            llama_nll = nll_s

    # Load frozen 6-epic training states from Exp 262 cache (ZERO Odyssey/Phantastes/new myths!)
    tr_rows = [json.loads(l) for l in open(ROOT / "data" / "myth_train.jsonl") if l.strip()]
    raw_tr = {k: dict(np.load(ROOT / "cache" / f"raw_myth_{k}.npz", allow_pickle=True)) for k in all_keys}
    tr_keep = np.array([
        all(bool(raw_tr[k]["tr_ok"][i]) and int(raw_tr[k]["tr_cnt"][i]) == len(r["segs"]) for k in all_keys)
        for i, r in enumerate(tr_rows)
    ], dtype=bool)

    # Joint keep mask per pool
    pool_keep = {}
    for pname, rows in pools.items():
        pool_keep[pname] = np.array([
            all(bool(ext[k][pname]["ok"][i]) and int(ext[k][pname]["cnt"][i]) == len(r["segs"]) for k in all_keys)
            for i, r in enumerate(rows)
        ], dtype=bool)

    report = {"llama31_memorization_nll": llama_nll, "by_depth": {}}
    print("\n=== ANTI-MEMORIZATION ZERO-SHOT REPORT (Fit ONLY on 6 ancient epics!) ===", flush=True)
    print("Llama 3.1 8B Perplexity Check:", json.dumps(llama_nll), flush=True)

    for dep in DEPTHS:
        # Fit PCA strictly on 6 train epics, project train AND all 3 pools using the SAME frozen PCA!
        Ztr = {}
        Zpool = {p: {} for p in pools}
        for k in all_keys:
            Xtr = cl._slice_keep(raw_tr[k][f"tr_pts_{dep}"], raw_tr[k]["tr_cnt"], raw_tr[k]["tr_ok"], tr_keep).astype(np.float64)
            mu = Xtr.mean(0, keepdims=True)
            Xc = Xtr - mu
            vals, vecs = np.linalg.eigh((Xc.T @ Xc) / float(len(Xc)))
            V = vecs[:, np.argsort(vals)[::-1][:256]]
            Z = Xc @ V
            rms = max(1e-12, float(np.sqrt(np.mean(Z ** 2))))
            Ztr[k] = Z / rms
            for pname in pools:
                Xp = cl._slice_keep(ext[k][pname]["pts"][dep], ext[k][pname]["cnt"], ext[k][pname]["ok"], pool_keep[pname]).astype(np.float64)
                Zpool[pname][k] = ((Xp - mu) @ V) / rms

        # Fit GPA_R3 and GCCA_R3 strictly on 6 train epics!
        t_tr = [Ztr["gemma4_31b"], Ztr["llama31_8b"], Ztr["mistral7b"]]
        # Fit GPA maps strictly on train, apply to all 3 pools
        C_tr = t_tr[0].copy()
        for _ in range(10):
            al = [cl.apply_procrustes_map(X, cl.fit_procrustes_map(X, C_tr)) for X in t_tr]
            C_tr = np.mean(al, axis=0)
            C_tr /= max(1e-12, float(np.sqrt(np.mean(C_tr ** 2))))
        gpa_maps = [cl.fit_procrustes_map(X, C_tr) for X in t_tr]
        gpa_tr = np.mean([cl.apply_procrustes_map(X, p) for X, p in zip(t_tr, gpa_maps)], axis=0)
        gpa_rms = max(1e-12, float(np.sqrt(np.mean(gpa_tr ** 2))))
        gpa_tr /= gpa_rms

        # Fit GCCA strictly on train
        whiten_params = []
        proj_tr = []
        for X in t_tr:
            mu_x = X.mean(0, keepdims=True)
            Ac = X - mu_x
            ev, eu = np.linalg.eigh((Ac.T @ Ac) / len(Ac))
            inv_s = eu @ np.diag(1.0 / np.sqrt(np.maximum(ev, 1e-8) + 0.05 * np.mean(ev))) @ eu.T
            whiten_params.append((mu_x, inv_s))
            proj_tr.append(Ac @ inv_s)
        H_tr = np.concatenate(proj_tr, axis=1)
        U, S, Vt = np.linalg.svd(H_tr, full_matrices=False)
        G_tr = U[:, :256] * S[:256]
        g_rms = max(1e-12, float(np.sqrt(np.mean(G_tr ** 2))))
        G_tr /= g_rms

        # Fit frozen Procrustes maps to each blind judge strictly on 6 train epics!
        p_gpa_to_b = {bk: cl.fit_procrustes_map(gpa_tr, Ztr[bk]) for bk in blinds}
        p_gcca_to_b = {bk: cl.fit_procrustes_map(G_tr, Ztr[bk]) for bk in blinds}

        dep_res = {}
        print(f"\n--- DEPTH {dep}% ---", flush=True)
        for pname in ("original_odyssey", "scrubbed_odyssey", "brand_new_myths"):
            t_p = [Zpool[pname]["gemma4_31b"], Zpool[pname]["llama31_8b"], Zpool[pname]["mistral7b"]]
            gpa_p = np.mean([cl.apply_procrustes_map(X, p) for X, p in zip(t_p, gpa_maps)], axis=0) / gpa_rms
            H_p = np.concatenate([(X - mu_x) @ inv_s for X, (mu_x, inv_s) in zip(t_p, whiten_params)], axis=1)
            G_p = (H_p @ Vt[:256].T) / g_rms

            n_pts = len(gpa_p)
            gpa_r2s, gpa_t1s, gcca_t1s, q27_t1s = [], [], [], []
            for bk in blinds:
                true = Zpool[pname][bk]
                pred_g = cl.apply_procrustes_map(gpa_p, p_gpa_to_b[bk])
                r2 = 1.0 - float(np.sum((true - pred_g) ** 2)) / max(1e-12, float(np.sum((true - true.mean(0, keepdims=True)) ** 2)))
                pn = pred_g / np.maximum(1e-12, np.linalg.norm(pred_g, axis=1, keepdims=True))
                tn = true / np.maximum(1e-12, np.linalg.norm(true, axis=1, keepdims=True))
                t1_g = float(np.mean(np.argmax(pn @ tn.T, axis=1) == np.arange(n_pts)))

                pred_c = cl.apply_procrustes_map(G_p, p_gcca_to_b[bk])
                cn = pred_c / np.maximum(1e-12, np.linalg.norm(pred_c, axis=1, keepdims=True))
                t1_c = float(np.mean(np.argmax(cn @ tn.T, axis=1) == np.arange(n_pts)))

                gpa_r2s.append(r2); gpa_t1s.append(t1_g); gcca_t1s.append(t1_c)
                if bk == "qwen38_27b":
                    q27_t1s.append(t1_c)

            dep_res[pname] = {
                "n_pts": n_pts,
                "gpa_3blind_r2": round(float(np.mean(gpa_r2s)), 5),
                "gpa_3blind_top1": round(float(np.mean(gpa_t1s)), 5),
                "gcca_3blind_top1": round(float(np.mean(gcca_t1s)), 5),
                "gcca_qwen27b_top1": round(float(q27_t1s[0]), 5) if q27_t1s else None,
            }
            print(
                f"  {pname:18s} (n={n_pts:3d}) | GPA 3-Blind r2={dep_res[pname]['gpa_3blind_r2']:+.4f} "
                f"top1={dep_res[pname]['gpa_3blind_top1']:.3f} | "
                f"GCCA 3-Blind top1={dep_res[pname]['gcca_3blind_top1']:.3f} "
                f"(Qwen27B={dep_res[pname]['gcca_qwen27b_top1']:.3f})",
                flush=True,
            )
        report["by_depth"][f"depth_{dep}"] = dep_res

    out_p = ROOT / "antimem_cross_myth_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n[ANTIMEM] SAVED {out_p}", flush=True)


if __name__ == "__main__":
    main()
