# Kropssprog

En Mac-app, der analyserer kropssprog og ansigtsudtryk hos personerne i et videoklip.

- Personerne i klippet findes automatisk og følges gennem hele klippet.
- Kroppen måles med 33 skeletpunkter: arme, hænder, skuldre, læn, rotation og bevægelse.
- Ansigtet måles med 478 punkter og 52 muskelbevægelser, som oversættes til FACS action units (AU1, AU4, AU12 …), smil med og uden øjenmuskler, blink, blik, hovedbevægelser og mulige mikroudtryk.
- Nederst er en tidslinje, hvor du markerer et interval. Klikker du på en person, får du en briefing om personens kropssprog i netop det interval.
- Al videobehandling sker lokalt på din Mac. Videoen forlader aldrig computeren.

> Kropssprog er flertydigt. Appen måler præcist, *hvad* krop og ansigt gør, men *hvad det betyder* er altid en tolkning. Briefingerne er hypoteser, ikke sandheder, og appen kan ikke afsløre løgn eller tanker.

## Kom i gang

### 1. Hent appen
1. Gå til [Releases → seneste](../../releases/tag/seneste) og hent **Kropssprog-mac.zip**. Kræver en Mac med Apple Silicon (M1 eller nyere).
2. Pak zip-filen ud og flyt **Kropssprog.app** til mappen Programmer.
3. Første gang: **højreklik på appen → Åbn → Åbn**. Appen er ikke signeret af Apple, så macOS spørger én gang. (Alternativt: Systemindstillinger → Anonymitet og sikkerhed → "Åbn alligevel".)

Første analyse henter de lokale analysemodeller (ca. 13 MB). Derefter virker analysen uden internet.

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
Vil du have de skarpeste briefinger, kan du under **Indstillinger** vælge *Claude API* og indsætte en nøgle fra [console.anthropic.com](https://console.anthropic.com). Nøglen gemmes i macOS' nøglering. Kun talmålingerne sendes til Claude, aldrig video eller billeder. Det koster typisk under 1 kr. pr. briefing.

## Sådan bruger du den
1. **Åbn klip** (⌘O): vælg videofil, situation (offentligt rum, interview, forhandling, forskning, andet) og skriv gerne en kort kontekst, fx hvem personerne er, og hvad der sker hvornår. Konteksten bruges af AI'en i tolkningen og kan ændres senere under *Kontekst…*.
2. Appen analyserer klippet. Det tager typisk ½–1× klippets længde. Resultatet gemmes, så klippet åbner med det samme næste gang.
3. **Markér et interval**: træk i tidslinjen, eller brug knapperne *Start her (I)* og *Slut her (O)*. Kanterne kan trækkes bagefter.
4. **Klik på en person** i videoen, i personlisten eller på personens bane i tidslinjen. Briefingen skrives i panelet til højre. Fanen *Målinger* viser de rå tal.
5. Dobbeltklik på en person i listen for at give personen et navn eller en rolle (fx "Kandidat"). Navnet bruges i briefingen.

Genveje: mellemrum = afspil/pause, ← → = et billede frem/tilbage (med Shift: 10 billeder), I/O = start/slut på markering.

I tidslinjen vises den valgte persons hændelser som prikker: rød = muligt mikroudtryk, gul = smil, grøn = hånd ved ansigt, grå = krydsede arme, blå = nik, lyserød = hovedrysten.

## Hvad måles
| Område | Signaler |
|---|---|
| Krop | krydsede arme, hånd ved ansigt/mund, hænder over skuldre, armåbenhed, hånd- og kropsbevægelse, skuldre trukket op, skulderhældning, læn frem/tilbage, kropsrotation |
| Ansigt | 17 FACS action units, smil med øjenmuskler (Duchenne) vs. socialt smil, skævt smil, følelseskomposit (glæde, overraskelse, frygt, vrede, afsky, tristhed, foragt) |
| Hoved og blik | blinkfrekvens, blik væk, hoveddrejning, bøjning, hældning, nik, hovedrysten |
| Mikroudtryk | korte udsving (under ½ sekund) i et følelsesudtryk i forhold til personens eget niveau |

Alle værdier sammenlignes med personens eget niveau i hele klippet (baseline), fordi afvigelser fra personens normale adfærd siger mere end absolutte værdier.

## Begrænsninger
- Mikroudtryk kræver god opløsning og billedfrekvens. Analysen kører som standard med 15 billeder/sek (kan hæves under Indstillinger).
- Ansigtsmålinger er mest pålidelige, når ansigtet er tæt på og vender mod kameraet. Personer langt væk får kun kropsmålinger.
- Personer, der forlader billedet længe, kan få et nyt nummer, når de kommer tilbage.
- Læn og rotation måles i forhold til kameraet.

## Udvikling
Kør fra kildekoden (kræver Python 3.10+): dobbeltklik **Start Kropssprog.command**, eller
```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m kropssprog
```
Tests: `pip install pytest && python -m pytest tests`. Byg selv appen på en Mac: `./scripts/build_mac_app.sh`. GitHub Actions bygger, tester og udgiver appen automatisk ved hvert push til `main`.

Struktur:
- `kropssprog/analysis/` – måling pr. billede (MediaPipe), tracking, signaler, hændelser og sammenfatning
- `kropssprog/briefing/` – briefing-motorer (Ollama, Claude, regelbaseret) og prompt
- `kropssprog/ui/` – vindue, videovisning, tidslinje og dialoger

Testklip, der er brugt under udviklingen: [Intel IoT DevKit sample videos](https://github.com/intel-iot-devkit/sample-videos) (CC BY 4.0). Analysemodeller: Google MediaPipe Pose Landmarker og Face Landmarker.
