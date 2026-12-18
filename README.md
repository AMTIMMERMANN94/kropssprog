# Kropssprog

En Mac-app, der analyserer kropssprog og ansigtsudtryk hos personerne i et videoklip.

- Personerne i klippet findes automatisk og følges gennem hele klippet.
- Kroppen måles med 33 skeletpunkter: arme, hænder, skuldre, læn, rotation og bevægelse.
- Ansigtet måles med 478 punkter og 52 muskelbevægelser, som oversættes til FACS action units (AU1, AU4, AU12 …), smil med og uden øjenmuskler, blink, blik, hovedbevægelser og mulige mikroudtryk.
- Tale og lyd: hvad der bliver sagt (lokal transskription med Whisper), hvem der taler, taletempo, stemmeleje og lydstyrke.
- Nederst er en tidslinje, hvor du markerer et interval. Klikker du på en person, får du en briefing om personens kropssprog og tale i netop det interval.
- Du kan chatte med sprogmodellen om klippet og stille opfølgende spørgsmål.
- Du kan åbne en videofil eller indsætte et YouTube-link.
- Al video- og lydbehandling sker lokalt på din Mac.

> Kropssprog er flertydigt. Appen måler præcist, *hvad* krop og ansigt gør, men *hvad det betyder* er altid en tolkning. Briefingerne er hypoteser, ikke sandheder, og appen kan ikke afsløre løgn eller tanker.

## Kom i gang

### 1. Hent appen
1. Gå til [Releases → seneste](../../releases/tag/seneste) og hent **Kropssprog-mac.zip**. Kræver en Mac med Apple Silicon (M1 eller nyere).
2. Pak zip-filen ud og flyt **Kropssprog.app** til mappen Programmer.
3. Første gang: **højreklik på appen → Åbn → Åbn**. Appen er ikke signeret af Apple, så macOS spørger én gang. (Alternativt: Systemindstillinger → Anonymitet og sikkerhed → "Åbn alligevel".)

Analysemodellerne til krop og ansigt følger med appen. Første gang du analyserer tale, henter appen talemodellen (ca. 250-500 MB alt efter valgt størrelse under Indstillinger). Derefter virker analysen uden internet, undtagen når du åbner et YouTube-link.

### 2. Gratis AI til briefingerne (anbefalet)
Briefingerne skrives som standard af en gratis sprogmodel, der kører på din egen Mac via Ollama:
1. Installér Ollama fra [ollama.com](https://ollama.com) og start programmet.
2. Åbn Terminal og kør:
   ```
   ollama pull gemma3:4b
   ```
   Har din Mac 16 GB hukommelse eller mere, giver `gemma3:12b` bedre briefinger (vælg den under Indstillinger bagefter).

Uden Ollama laver appen en enklere regelbaseret beskrivelse.

### 3. Valgfrit: Claude API
Vil du have de skarpeste briefinger, kan du under **Indstillinger** vælge *Claude API* og indsætte en nøgle fra [console.anthropic.com](https://console.anthropic.com). Nøglen gemmes i macOS' nøglering. Kun målingerne og udskriften af talen sendes til Claude, aldrig video, billeder eller lyd. Det koster typisk under 1 kr. pr. briefing.

## Sådan bruger du den
1. **Åbn klip** (⌘O): vælg en videofil eller indsæt et YouTube-link, vælg situation (offentligt rum, interview, forhandling, forskning, andet) og skriv gerne en kort kontekst, fx hvem personerne er, og hvad der sker hvornår. Konteksten bruges af AI'en i tolkningen og kan ændres senere under *Rediger kontekst…*.
2. Appen henter klippet (ved YouTube-link) og analyserer krop, ansigt og tale. Det tager typisk ½–2× klippets længde. Resultatet gemmes, så klippet åbner med det samme næste gang (se *Seneste klip*).
3. **Markér et interval**: træk i tidslinjen, eller brug *Markér start (I)* og *Markér slut (O)*. Kanterne kan trækkes bagefter.
4. **Klik på en person** i videoen, i personlisten eller på personens bane i tidslinjen, og tryk *Lav briefing*. Briefingen skrives i fanen *Briefing*.
5. Fanen **Chat**: stil spørgsmål om klippet, fx "Virker hun nervøs, da lønnen bliver nævnt?". Svarene bygger på målingerne af krop, ansigt og tale. (Kræver Ollama eller Claude.)
6. Fanen **Tale** viser udskriften med tid og taler. Klik på en linje for at springe dertil. Fanen **Målinger** viser tallene bag briefingen.
7. Dobbeltklik på en person i listen for at give personen et navn eller en rolle (fx "Kandidat"). Navnet bruges i briefing og chat. To personer kan ikke have samme navn.
8. Tidspunkter i briefing, chat og målinger er links: klik for at springe dertil og markere stedet. Vælg slowmotion (0,5×, 0,25× eller 0,1×) ved afspilningsknappen, eller tryk **S** for at skifte hastighed.

Genveje: mellemrum = afspil/pause, S = skift hastighed (slowmotion), ← → = et billede frem/tilbage (med Shift: 10 billeder), I/O = start/slut på markering.

I tidslinjen vises hver persons hændelser som markører med både farve og form, forklaret i signaturen under tidslinjen. Den øverste bane viser, hvornår der tales. Appen følger macOS' lyse eller mørke udseende.

## Troværdighed (mulige tegn på løgn)
Vælg **Analysefokus: Troværdighed** når du åbner et klip, eller slå **Troværdighed** til i værktøjslinjen. Så:
- finder appen *hotspots*: steder, hvor mindst tre kanaler afviger fra personens eget normale niveau samtidig. Kanalerne er ord (fx "helt ærligt", "jeg kan ikke huske", benægtelser og sproglig afstand), stemme (pauser før svar, fyldord, tempo, leje, styrke), ansigt (mikroudtryk, læber presset sammen, mundvige ned, skævt smil), krop (selvberøring, frysning, uro) og blik (kigger væk, blinkbyger);
- markerer den modsætninger mellem ord og krop, fx "ja" mens hovedet rystes;
- vises hotspots som orange stjerner i tidslinjen og øverst under *Målinger*;
- skriver briefing og chat en troværdighedsanalyse med baseline, steder værd at undersøge, ordvalg, mulige forklaringer og forslag til opfølgende spørgsmål.

> Der findes intet sikkert tegn på løgn, og selv trænede eksperter rammer kun lidt over tilfældighed. Tilstanden viser, hvor man bør se og spørge nærmere. Den afgør ikke, om nogen lyver, og de samme tegn ses ved nervøsitet, ubehag eller koncentration.

## Hvad måles
| Område | Signaler |
|---|---|
| Krop | krydsede arme, hånd ved ansigt/mund, hænder over skuldre, armåbenhed, hånd- og kropsbevægelse, skuldre trukket op, skulderhældning, læn frem/tilbage, kropsrotation |
| Ansigt | 17 FACS action units, smil med øjenmuskler (Duchenne) vs. socialt smil, skævt smil, følelseskomposit (glæde, overraskelse, frygt, vrede, afsky, tristhed, foragt) |
| Hoved og blik | blinkfrekvens, blik væk, hoveddrejning, bøjning, hældning, nik, hovedrysten |
| Ansigtsudtryksmodel | en trænet model (HSEmotion, AffectNet) vurderer hvert analyseret billede (standard 25 pr. sekund): vrede, foragt, afsky, frygt, glæde, neutral, tristhed, overraskelse |
| Mikroudtryk | korte udsving (højst ½ sekund) i udtryksmodellen, som falder tilbage igen, helst understøttet af de tilsvarende action units |
| Tale og lyd | udskrift, sprog, hvem der taler (gættet ud fra stemmegrupper og mundbevægelser; usikre linjer markeres), taletid, ord pr. minut, stemmeleje og lydstyrke i forhold til personens eget niveau |

Alle værdier sammenlignes med personens eget niveau i hele klippet (baseline), fordi afvigelser fra personens normale adfærd siger mere end absolutte værdier.

## Begrænsninger
- Mikroudtryk kræver god opløsning og billedfrekvens. Analysen kører som standard med 15 billeder/sek (kan hæves under Indstillinger).
- Ansigtsmålinger er mest pålidelige, når ansigtet er tæt på og vender mod kameraet. Personer langt væk får kun kropsmålinger.
- Personer, der forlader billedet længe, kan få et nyt nummer, når de kommer tilbage.
- Læn og rotation måles i forhold til kameraet.
- Hvem der taler, gættes ud fra mundbevægelser. Taler en person uden for billedet, vises talen uden taler.
- YouTube ændrer jævnligt sin side. Virker et link ikke, så hent en ny version af appen, eller gem videoen og åbn filen.

## Udvikling
Kør fra kildekoden (kræver Python 3.10+): dobbeltklik **Start Kropssprog.command**, eller
```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m kropssprog
```
Tests: `pip install pytest && python -m pytest tests`. Byg selv appen på en Mac: `./scripts/build_mac_app.sh`. GitHub Actions bygger, tester og udgiver appen automatisk ved hvert push til `main`.

Struktur:
- `kropssprog/analysis/` – måling pr. billede (MediaPipe), tracking, signaler, hændelser og sammenfatning
- `kropssprog/analysis/audio.py` – lyd, stemme og transskription (faster-whisper)
- `kropssprog/sources.py` – YouTube-links (yt-dlp)
- `kropssprog/briefing/` – briefing- og chatmotorer (Ollama, Claude, regelbaseret) og prompts
- `kropssprog/ui/` – vindue, tema, videovisning, tidslinje og dialoger

Testklip, der er brugt under udviklingen: [Intel IoT DevKit sample videos](https://github.com/intel-iot-devkit/sample-videos) (CC BY 4.0). Analysemodeller: Google MediaPipe Pose Landmarker og Face Landmarker.
