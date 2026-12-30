# NegPy brukerveiledning

NegPy gjør skanninger av filmnegativer og dias til ferdige bilder. Originalfilene dine endres aldri. NegPy lagrer redigeringene dine i en lokal database. Velg språk under Innstillinger → Grensesnitt → Språk, og start NegPy på nytt. Systemstandard følger systemspråket og bruker engelsk når NegPy ikke har det språket. Når et panel mangler oversettelse, viser NegPy den engelske teksten.

<!-- panel:library src:8af7450c -->
### Bibliotek

Fanen **Bibliotek** (`Ctrl+L`) viser **rullene** dine. En rull er en navngitt gruppe bilder, vanligvis én film: en **mapperull** eller en **virtuell rull**. Importen husker mappen. NegPy flytter, gir nytt navn til eller sletter aldri filene dine.

*   **+**: **Importer mappe som rull…** gjør en mappe til én rull og åpner den. **Importer undermapper som ruller…** gjør hver undermappe med bilder til en rull. Mapper du slipper på Biblioteket, importeres også.
*   **Skann ny rull…**: setter opp neste rull som skal skannes.
*   **Klikk** en rull for å se noen av fotoene og opplysningene over listen. **Dobbeltklikk** den (eller trykk Enter) for å åpne den.
*   **⋮** eller høyreklikk viser hva du kan gjøre med en rull nå: **Åpne**, **Last ut alle…**, **Rullanalyse**, **Gi nytt navn…**, **Finn mappe…**, **Fjern manglende bilder…**, **Lagre i mapperull**, **Gjenopprett fjernede bilder…**, **Tilbakestill rull…** og **Slett…**. Slett beholder filene og de delte redigeringene deres og glemmer resten. Oppdater legger ikke til en slettet mapperull igjen.
*   **Filtrer ruller…** (`Ctrl+F`) finner ruller etter navn, mappe eller film. **Sorter** ordner dem etter navn eller etter datoen du la dem til. **⋮ → Oppdater** finner nye undermapper og teller bildene på nytt. **⋮ → Søkefiltre…** viser mappenavn som hoppes over (først `export`). Et filter skjuler en rull det hopper over, og innstillingene beholdes.

En rull der mappen eller bildene er flyttet utenfor NegPy, viser **mappen mangler** eller **filer mangler**. **Finn mappe…** finner den nye mappen. Et mappenavn som samsvarer med utstyret ditt ("penf" for "Pen F"), åpner Rullinnstillinger ferdig utfylt.

En mapperull inneholder bare filene i sin egen mappe. En fil du legger til fra en annen mappe, blir værende bare i denne økten.

Bruk filmstripen for å lagre bildene i filmstripen som en rull. **Lagre i mapperull** gjør bilder som alle kommer fra én mappe, til rullen for den mappen. De andre filene i mappen vises som fjernet. **Lagre som virtuell rull…** beholder nøyaktig disse bildene, fra hvilke som helst mapper. Lagre i mapperull gjør også en virtuell rull fra én mappe til rullen for den mappen. Den nye rullen starter med den åpne rullens innstillinger, kortlåser og redigeringene som bare ble gjort i den rullen. Et bilde har én redigering i hver rull som inneholder det. Høyreklikk → **Rediger uavhengig i denne rullen** gir det en egen redigering i én rull.

<!-- panel:frames src:29f0af49 -->
### Filmstripe

**Filmstripen** viser de åpne bildene på én rad. Dra den øvre kanten av stripen opp for å gjøre bildene større. Et dobbeltklikk åpner fanen **Bilde**.

Raden **Rull** på verktøylinjen inneholder:

*   Navnet på rullen og antallet bilder, beholdte og forkastede.
*   **Filterfeltet**: skriv en del av et filnavn, eller uttrykk som `film:portra iso:>=400` (se nedenfor). Søkeknappen, eller **Enter**, søker i hele biblioteket.
*   **Sorter**: etter navn, dato, scene, eller etter rull og bildenummer.
*   **Arkfilter**: alle bilder, bare beholdte, skjul forkastede, bare umerkede, eller bildene Autoroter var usikker på. Knappen er uthevet mens et filter skjuler bilder.
*   **Rullinnstillinger** (merkelappen): detaljer om utstyr og film for dette bildet, utvalget eller rullen.
*   **Bruk**: kopierer valgte innstillinger fra dette bildet til utvalget eller rullen.
*   **Bilder**: **Legg til filer…**, **Legg til mappe…**, **Importer rullnotater…**, **Lagre i mapperull**, **Lagre som virtuell rull…**, **Oppdater miniatyrbilder**, **Aktiv mappe** (laster inn nye filer som en skanner lagrer i mappen til det nyeste bildet), **Last ut…**, **Last ut alle…** (tømmer filmstripen; rullen blir værende i biblioteket), **Tilbakestill bilder til standard…**, **Gjenopprett fjernede bilder…** og **Veiledning for filmstripen…**.

Rutenettknappen åpner **lysbordet** (`Shift+G`): hele rullen i rader, for sortering. Et klikk velger et bilde, og et dobbeltklikk eller `Enter` åpner det i fanen **Bilde**. Verktøylinjen virker på de valgte bildene: **Behold**, **Forkast**, roter og speilvend, **Autobeskjær** og **Eksporter**, og menyen **Valgte** inneholder hele høyreklikkmenyen. Glidebryteren **Bilder per rad**, `+` og `-`, eller `Ctrl` med rullehjulet endrer bildestørrelsen. `Esc` går tilbake, og det gjør også et lerretsverktøy eller en titt.

#### Filtrering

Et vanlig ord samsvarer med filnavnet. `field:value`-uttrykk samsvarer med bildedata, og en innledende `-` utelukker:

| Uttrykk | Finner |
|---|---|
| `film:portra` | filmtype som inneholder "portra" |
| `camera:"Nikon F3"` | anførselstegn for en verdi med mellomrom |
| `iso:>=400` | tall tar også `>`, `>=`, `<`, `<=` |
| `date:2024-03` · `shot:>=1998` | fildato · opptaksdato |
| `place:tokyo` · `lens:` · `roll:` | andre metadatafelt |
| `scene:beach` | bilder i en scene |
| `keeper:` · `rejected:` · `edited:` | merkede eller redigerte bilder |

Uttrykk kan kombineres: `film:portra iso:>=400 -rejected:`. Metadatauttrykk samsvarer bare med bilder der du har fylt ut metadataene. **Søk etter betydning** (slå det på i Innstillinger → ML-modeller) finner bilder etter en beskrivelse, for eksempel "en hund på en strand".

<!-- panel:analysis src:5a2295d5 -->
## 3. Analyseavlesning

Denne avlesningen beskriver det gjeldende bildet mens du redigerer.

#### Diagram

*   **Kurve**: papirets kurve, fra negativet (bortover) til kopien (oppover). Brattere betyr mer kontrast. **Negativ** og **Kopi** viser hvert sitt histogram; **Begge** viser begge. Hold pekeren over for å følge en tone til sonen.
*   **Bølgeform**: lysheten i kopien over bildet.
*   **Parade**: rød, grønn og blå side om side; et grått motiv ligger i samme høyde i alle tre. **Paradeoverlegg** legger de tre i ett plott.
*   **Vektorskop**: fargene i kopien rundt et midtpunkt. En klynge utenfor midten er et fargestikk.

**Log** viser små områder, som klipping.

**Analyseoverlegg** (knappen med den lille rammen): diagrammet på bildet mens kortet er lukket.

#### Klipping

Trekanter advarer om helt svart eller helt hvitt i kopien. **Klippeoverlegg** (knappen med stripene) markerer disse delene på bildet. **Soneutheving** (markørknappen) viser bare sonen under pekeren på bildet.

#### Soner og soneplassering

**Gråkilen** under kurven kopierer 21 grå trinn; hvite merker omslutter trinnene som fortsatt skilles. Toner utenfor kopieres uten detaljer, og diagrammet fargelegger dem. **Sonestripen** viser hvor mye av bildet som havner i hver sone, fra 0 (svart) til X (hvit). Dobbeltklikk den (eller trykk `Shift+Z`) for **soneoverlegget**, som farger bildet etter sone.

Klikk en sone på stripen, og så et punkt på bildet, så kopieres punktet i den sonen. Én nål angir Kopitetthet; en andre angir også ISO-R-gradering. **Plasser soner** (eller Enter) bruker resultatet; `Esc` avbryter.

#### Avlesninger

Linjen under diagrammet har de første **Avlesninger**; pilen åpner resten. Gult er en advarsel; hold pekeren over for detaljer.

**Filmbase** (trådkorset): klikk den klare filmen mellom bildene for å angi basen avlesningene måler fra.

*   **Negativ**: flatt, normalt eller kontrastrikt, med tetthetsomfanget (Δ).
*   **Mellomtoner**: lyst (positiv) eller mørkt (negativ) bilde, i blendertrinn.
*   **Svart**, **Hvit**: andel av negativet som kopieres uten detaljer.
*   **Klipping**: andel av kopien som er helt svart, og så helt hvit.
*   **Skanneklipping**: andel av hver kanal ved skannerens maksimum. Ingen redigering retter det; eksponer skanningen lavere.
*   **Reparer**: andel av bildet som støvfjerningen skrev om.
*   **Fargeomfang**: andel som prøveskriveren ikke kan gjengi, under prøvetrykk på skjerm.

<!-- panel:basic src:24d3a440 -->
### Grunnleggende: kontrollene de fleste bilder trenger

Den første fanen under **Bilde**. Hver kontroll her er den samme som på sitt eget kort, så en endring vises begge steder.

*   **Auto**: NegPy angir lyshet og kontrast for hvert bilde (Autotetthet og Autogradering sammen).
*   **Velg WB**: klikk på noe i bildet som skal være grått, så korrigerer NegPy fargen.
*   **Prøvestripe**: legger lysere, mørkere, mykere og hardere versjoner rundt bildet. Klikk den du liker.
*   **Autobeskjær**: finner kantene i bildet og beskjærer etter dem.
*   **Kopitetthet**: hvor lys eller mørk kopien er. Lavere er lysere.
*   **ISO-R-gradering**: kontrasten. Et lavere tall gir mer kontrast.
*   **Temperatur**: gjør bildet varmere eller kaldere.
*   **Fargestoffseparasjon**: fargestyrke i kopien. 1 er uendret.
*   **Skarphet**: gjør detaljene skarpere.
*   **Kopipapir**: papiret bildet kopieres på.

Når denne fanen åpnes, går kortene Filtrering, Tone og Papirrespons tilbake til **Global**, så disse kontrollene endrer hele bildet.

<!-- panel:autocrop src:ddc1a630 -->
### 4.1 Beskjæring

Velg den delen av bildet du vil beholde, selv eller med autobeskjæring.

*   **Tegn**: dra en beskjæring på bildet. Dra et hjørne for å endre størrelsen, innsiden for å flytte den, eller utenfor boksen for å rotere. `Enter` eller **Ferdig** beholder beskjæringen, og `Esc` setter tilbake beskjæringen du hadde før. På et dreid eller vippet bilde stopper beskjæringen ved kanten av skanningen. **×** fjerner en beskjæring du har tegnet. Tegning slår av autobeskjæring.
*   **Autobeskjær** (også på linjen i fanen Geometri): finner kantene i bildet og beskjærer etter dem. Den leter bare én gang: når du dreier eller vipper bildet, følger beskjæringen med. Slå Autobeskjær av og på for å lete på nytt.
*   **Forhold**: formen på beskjæringen, for eksempel `3:2` eller `1:1`, dreid for å passe bildet. **Fri** bruker formen NegPy finner, og du kan dra én side om gangen. **Oppdag** velger den nærmeste standardformen.
*   **Veiledning**: komposisjonslinjer, for eksempel tredjedeler, mens du tegner. Roterknappen dreier dem.
*   **Modus** (folden Innstillinger for autobeskjæring): **Bare bildet** beskjærer til bildet. **Filmkant** beholder hele filmen med kanten og hullene.
*   **Beskjæringsforskyvning** og **Justering av filmkant** (folden under Modus): flytter beskjæringen innenfor (positiv) eller utenfor (negativ) den funne kanten, og angir hvor langt den skjærer inn i filmkanten (Bare bildet). 0 % stopper ved filmkanten og 100 % ved bildekanten; over 100 % skjærer inn i bildet for å fjerne en hvit kant.
*   **Rett opp først**: retter bildet etter filmkantene før autobeskjæring beskjærer det.
*   **Snu etter beskjæring**: snur bildet rett vei etter at autobeskjæring har beskåret det. Et bilde du selv har rotert, blir stående som det er.
*   **Beskjær alle bilder** (Bare bildet): beskjærer alle bilder sammen. Tydelige bilder hjelper utydelige, og beskjæringer du har tegnet, blir stående.

Autobeskjæring krever at skannerlyset eller holderen er den lyseste delen av skanningen. Den lar et bilde være i fred når bildet er like lyst som lyset, eller når neste bilde fyller en stor del av én side. Beskjær et slikt bilde selv, eller bruk **Filmkant** og juster innover.

<!-- panel:geometry src:00371d01 -->
### 4.2 Rett opp

Drei bildet og sett det i vater.

*   **Roter** og **Speilvend**: drei bildet en kvart omdreining, eller speilvend det. Verktøylinjen har **Roter**, og **⋯**-menyen har begge.
*   **Autoroter**: snur bildet, eller alle valgte bilder, rett vei i kvarte omdreininger. Et bilde uten en tydelig vei opp blir stående som det er; **Autoroter usikker** i arkfilteret viser bare de bildene. **Autoroter rullen** (kortet Oppsett i fanen Rull) snur alle bildene.
*   **Vater**: tegn en linje langs horisonten eller en loddrett kant, så roteres bildet til det er i vater.
*   **Rett mot film** (også på linjen i fanen Geometri): retter bildet inn etter kantene på filmen. Den ser bort fra innholdet i bildet, så et bilde tatt på skrå blir stående på skrå.
*   **Finrotasjon**: dreier bildet litt. Positiv er med klokken. En beskjæring du har tegnet, krymper for å holde seg innenfor skanningen, også med Tilt og Sving. Den vokser igjen når du dreier tilbake, helt til du lukker NegPy.
*   **Tilt** og **Sving** (fold): rett opp en bygning fotografert nedenfra (Tilt) eller en vegg fotografert fra siden (Sving). **Tegn linjer** angir begge ut fra linjer langs de fire filmkantene.
*   **Beskjær tomme hjørner**: beskjærer bort de tomme hjørnene som rotasjon, Tilt og Sving etterlater.

NegPy snur også hvert nye bilde rett vei én gang, første gang du laster det. NegPy husker resultatet og bruker det hver gang du åpner eller eksporterer bildet. Dette regnes ikke som en redigering, så bildet følger fortsatt standardene dine. Et bilde du har redigert eller snudd, blir som det er. For å slippe dette slår du av **Autoroter nye bilder** i Innstillinger → ML-modeller.

Autoroter trenger en liten modell (43 MB). NegPy tilbyr nedlastingen første gang modellen trengs. Innstillinger → ML-modeller har også modellen **Lite**: en mindre nedlasting (10 MB) og raskere på de fleste datamaskiner, men usikker på noen flere bilder.

Beskjær før en stor Tilt eller Sving, ellers kan filmkanten komme til syne og gjøre kopien mørkere. Objektivforvrengning rettes i **Optikk** ([§10.7](#107-optics)).

<!-- panel:tone src:fe45925b -->
### 5.1 Tone: lyshet og kontrast

Hvor lys eller mørk kopien er, og hvor mye kontrast den har.

*   **Kopitetthet**: hvor lys eller mørk kopien er (eksponeringstiden i mørkerommet). Lavere er lysere.
*   **ISO-R-gradering**: kontrast (papirgraderingen i mørkerommet). Et lavere tall gir mer kontrast; omtrent 110 er normalt.
*   **Auto** (tryllestaven, også på linjen i fanen Eksponering): **Autotetthet** og **Autogradering** angir lyshet og kontrast for hvert bilde, så en rull kopieres jevnt. En glidebryter viser da den automatiske verdien: flytt den for å justere, og dobbeltklikk den for å gå tilbake. Høyreklikk tryllestaven for å slå begge på eller av. Auto-menyen har også:
    *   **Angi mål…**: lysheten og kontrasten Auto sikter mot.
    *   **Bak inn autotetthet/-gradering**: beholder de automatiske verdiene for dette bildet og slår av Auto for det.
    *   **Hold svart**: når du gjør skyggene lysere, forblir de dypeste svarttonene svarte.
*   **Prøvestripe** (`Shift+T`): versjoner rundt bildet, mørkere nedover og med mer kontrast mot høyre. Klikk en for å gå dit, og trykk så **Behold**.
*   **Skyggetetthet** / **Høylystetthet** (folden under Kopitetthet): gjør bare skyggene eller høylysene mørkere eller lysere.
*   **Skyggegradering** / **Høylysgradering** (folden under ISO-R-gradering): kontrast bare i skyggene eller høylysene.
*   **Hvitpunkt** / **Svartpunkt**: hvor tidlig de lyse delene når hvitt og de mørke delene når svart. Høyere gjør den enden lysere; lavere gjør den mørkere.
*   **Kopieringshjelpemidler** (fold):
    *   **Forbelysning**: henter tilbake detaljer i de lyseste områdene.
    *   **Diffusjon**: en myk glød; mørke områder sprer seg inn i lyse.
    *   **Kontrastmaske**: åpner store mørke områder og holder tilbake store lyse, og beholder fine detaljer. I mørkerommet får en kopist dette med en myk, uskarp maske lagt på negativet. I digital kopiering får Fujifilm Frontier-skannere en lignende virkning med HyperTone. Områder langt fra mellomgrå endres mest, så et bilde med lav kontrast endres lite.
*   **Global / R / G / B**: R, G eller B bruker graderingene og punktene på bare én farge, for et fargestikk som er ulikt i skygger og høylys.

<!-- panel:color src:cab0204d -->
### 5.2 Filtrering: fargebalanse

Korrigerer fargen i kopien, slik fargefiltrene i et forstørrelsesapparat i mørkerommet gjør. **Global / Skygger / Høylys** bruker fargekontrollene på hele bildet, eller mest på de mørke eller lyse delene.

*   **Velg WB**: klikk på noe i bildet som skal være grått, så korrigerer NegPy fargen slik at det blir grått.
*   **Temperatur**: gjør bildet varmere eller kaldere.
*   **Cyan / Magenta / Gul**: forskyver fargen mellom cyan og rødt, magenta og grønt, eller gult og blått.
*   **Fargering** (`Shift+F`): legger seks litt ulike farger rundt bildet. Klikk den som ser riktig ut, og trykk så **Behold**. Den kan endre hele bildet, eller mest skyggene eller høylysene.
*   **Fjerning av fargestikk**: fjerner et fargestikk som er ulikt i de mørke og lyse delene av bildet. Den starter på 0,5 (halvparten) for fargenegativer og på 0 for dias. Blader, himmel og vann regnes ikke som grått, så de beholder fargen.
*   **Filter**: et farget filter, som på kameraobjektivet for svart-hvitt-film. Det vises bare for et fargenegativ eller fargedias i S/H, og erstatter kontrollene ovenfor. Hvert filter gjør fargene motsatt av sin egen mørkere. Gul #8, Dyp gul #15, Oransje #21 og Rød #25 gjør en blå himmel mørkere, trinn for trinn. Rød gjør også blader mørke og hud blek. Gulgrønn #11 og Grønn #58 gjør blader lysere og hud mørkere. Ingen gir utseendet til en vanlig svart-hvitt-film.

<!-- panel:paper src:2c033dcc -->
### 5.3 Papirrespons: papiret

Papiret bildet kopieres på, og hvordan det gjør lys om til toner fra svart til hvitt.

*   **Kopipapir**: papiret. Et ekte papir angir kontrastkurven og fargene ut fra produsentens data. **Digital (Adobe RGB)**, standarden, er et ideelt papir. **Digital (Pakon)** har fargene til en Pakon-laboratorieskanner. **Digital (Frontier)** har fargene og kontrastkurven til en laboratorieskanning fra Fujifilm Frontier. **Digital (Nikon Scan)** har dem fra Nikon Scan, programvaren til Nikon Coolscan-filmskannerne.
*   **Prøvestripe for papir** (den stripete knappen): kopierer bildet på hvert papir, i gruppene fra listen Kopipapir. Klikk et papir for å bruke det, og trykk så **Behold**. Et dobbeltklikk gjør begge deler.
*   **Fargestoffseparasjon**: fargestyrke i kopien. 1 er uendret. **Separasjonsdemping** legger mer av endringen på matte farger og mindre på sterke. **Kroma** i fanen Utseende endrer i stedet alle farger likt.
*   **Papirhvitt**: viser hvitfargen til ekte papir, litt mørkere enn rent hvitt.
*   **Papirsvart**: viser svarttonen til ekte papir, litt lysere enn rent svart.
*   **Kurveform** (fold):
    *   **Snap**: mellomtonekontrast. Svart og hvitt flytter seg ikke.
    *   **Tå**: former hvordan skyggene går over i svart. Positiv gjør overgangen mykere og åpner skyggene, negativ gjør den hardere. Svart flytter seg ikke.
    *   **Skulder**: former hvordan høylysene går over i hvitt. Positiv gjør overgangen mykere, negativ gjør den hardere og kan miste detaljer. Hvitt flytter seg ikke.
*   **Global / R / G / B**: R, G eller B bruker kurvekontrollene på ett fargelag.

<!-- panel:local src:bc90ca3f -->
### 5.4 Skygging og etterbelysning: gjør områder lysere eller mørkere

Tegn en form, og gjør så bare det området lysere (skygging) eller mørkere (etterbelysning). Et dias bruker ikke dette kortet, men maskene blir stående.

*   **Tegn**: klikk for å plassere punkter. Dobbeltklikk, trykk Enter eller klikk nær starten for å lukke formen. Dra et punkt for å flytte det, klikk en "+" på en kant for å legge til et, og høyreklikk et punkt for å slette det.
*   **Oval**: dra ut en oval. Håndtakene flytter, strekker og dreier den.
*   **Kort**: en etterbelysning som toner ut, som et kort som flyttes over papiret. Dra fra kanten med full styrke (heltrukket linje) til der den slutter (stiplet linje).
*   **Maskeliste**: klikk en maske for å velge den. Ikonene slår den på eller av, inverterer den (virker overalt unntatt innenfor den), viser omrisset eller sletter den. Kontrollene for den valgte masken vises under listen.
*   **Etterbelysning**: positiv gjør området mørkere, negativ gjør det lysere. Enheten er blendertrinn: +1 dobler lyset.
*   **Mykning**: hvor myk kanten er.
*   **Gradering**: kontrast innenfor masken. Negativ gir mer kontrast.
*   **Forbelysning**: henter tilbake detaljer i lyse områder innenfor masken, som Forbelysning på kortet Tone.
*   **Filtrering** (fold): **Cyan**, **Magenta** og **Gul** endrer fargen bare innenfor masken, i tillegg til kortet Filtrering. Mer Gul varmer opp en blå skygge. Svart-hvitt bruker den ikke.
*   **Tonegrense**: **Høylys** eller **Skygger** får masken til å virke bare på toner lysere eller mørkere enn **Tonesone** (0 er svart, V mellomgrå, X hvit). En etterbelysning av himmelen stopper da ved horisonten. **Tonemykhet** angir hvor gradvis den starter.

**Kopieringsnotater** (`Shift+N`) markerer maskene på bildet med numre og verdier, slik notatene til en kopist gjør.

<!-- panel:lab src:83649d68 -->
### 6.1 Lab: farge og detaljer

Justeringene en laboratorieskanner gjør etter kopien.

*   **Kroma**: fargestyrke. 1 er uendret, 0 er svart-hvitt.
*   **Hudbeskyttelse**: hindrer at hudtoner får for sterk farge.
*   **Kromastøyreduksjon**: fjerner fargede prikker. Filmkornet blir stående. Den er på 2,5 for fargefilm.
*   **Skarphet**: gjør detaljer skarpere uten fargede kanter. Folden inneholder **Metode** (Uskarp maske gjør kantene skarpere; Dekonvolusjon opphever skannerens uskarphet), **Radius** (størrelsen på detaljene, i eksporterte piksler; vurder den i **Eksportstørrelse** eller med **Kornfokuserer**) og **Maskering** (gjør bare kanter skarpere, så himmel og hud holder seg jevne).
*   **Automaskering** (tryllestaven ved siden av Metode, også i fanehodet): angir Maskering ut fra kornet i hvert bilde. Maskering viser verdien som brukes, og en dragning flytter den opp eller ned derfra. En eksport måler kornet på nytt i sin egen størrelse.
*   **CLAHE**: lokal kontrast, for å få frem detaljer. Sterke verdier kan se unaturlige ut.
*   **Kornreduksjon**: jevner ut filmkornet og beholder kantene. Den måler kornet i hver skanning, så én verdi passer til enhver film og skanner. Effekten vises ved 100 % zoom. Når GPU-akselerasjon er av, bruker du **Eksportstørrelse** eller **Kornfokuserer**. Den er av ved 0.
*   **Glød** (folden Effekter): en myk glød rundt lyse områder, som den myke fokusen i en minilab-skanner.
*   **Halasjon** (folden Effekter): en rød glød rundt lyse områder, slik noen filmer gir.

<!-- panel:altproc src:7e43d656 -->
### 6.2 Alternative prosesser

Historiske kopieringsprosesser for S/H-negativer. Annen film viser ikke dette kortet. Velg **Ingen**, **Lith**, **Cyanotypi** eller **Sabattier**, så vises bare kontrollene for den prosessen.

#### Lith

Kremaktige, varme høylys og harde, dype svarttoner. Kopipapiret under Papirrespons angir fargen. Bare selen- og gulltonerne virker på en lith-kopi.

*   **Eksponering**: mer gir varmere, mer fargerike høylys og mykere toner.
*   **Snappunkt**: når kopien tas ut av fremkalleren. Høyere gir dypere, kaldere svarttoner.
*   **Brådhet**: hvor brått skyggene blir svarte.

#### Cyanotypi

En blå kopi med grønne høylys. Tonere virker ikke på den; bruk Bleking og Tannin.

*   **Sensibilisator**: **Klassisk** gir en lys blåfarge med grønne høylys. **Ny** gir dypere, renere blåtoner.
*   **Eksponering**: mer gjør kopien blåere.
*   **Eksponeringsskala**: kontrast. En kortere skala gir mer kontrast.
*   **Bleking**: fjerner blått, høylysene først.
*   **Tannin**: gjør blekede områder brune. Bruk Bleking først for en helt brun tone.

#### Sabattier

Et lysglimt under fremkallingen. De lyse tonene snus mot grått, og tynne lyse linjer (Mackie-linjer) dukker opp langs kantene mellom mørkt og lyst.

*   **Styrke**: lengden på lysglimtet. Over 1 snus de lyse tonene.
*   **Ny eksponering**: hvor reverseringen starter. Mørkere toner blir som de er.
*   **Agitasjon**: mindre agitasjon gir bredere Mackie-linjer.

<!-- panel:toning src:8aa1a282 -->
### 6.3 Toning

Tonere er kjemiske bad som endrer fargen på en S/H-kopi. Delt toning legger farge til enhver kopi.

**Kjemisk toning** (S/H-negativer og S/H-dias) virker i rekkefølgen som vises:

*   **Selen**: dypere, kaldere svarttoner.
*   **Sepia**: varm brun, fra høylysene og nedover.
*   **Gull**: blåsvart. Over sepia gir den oransjerøde høylys.
*   **Jernblå**: blå skygger og marineblå svarttoner.
*   **Kobber**: rosa til teglrødt. Svarttonene blir svakere.
*   **Vanadium**: grønne mellomtoner og høylys. Svarttonene forblir svarte.

På en lith-kopi virker bare Selen og Gull. På en cyanotypi virker ingen toner.

**Delt toning** (alle kopier): **Skyggestyrke** og **Høylysstyrke** legger farge til skyggene og høylysene. **Skyggetone** og **Høylystone** velger fargen, og vises når styrken er over 0.

<!-- panel:retouch src:23ea2141 -->
### 7.1 Retusj: støv, hår, riper

Fjerner støv, hår og riper. Hver reparasjon bygges opp fra den rene filmen rundt den.

*   **Overlegg**: **Merket** viser hva støvfjerningen fant, sterkere der ICE endret mer. **IR** viser skanningens infrarøde kanal.
*   **Optisk fjerning** (også på linjen i fanen Etterarbeid): finner støv og hår selv. **Flekkterskel** og **Hårterskel**: lavere finner flere, men kan fjerne ekte detaljer; 1 er av. **Størrelse**: det største støvet som fjernes. For å beskytte et område høyredrar du over det eller høyreklikker et merke; pekerknappen hopper over høyreklikkmenyen.
*   **IR-fjerning** (skanninger med en infrarød kanal, også på linjen i fanen Etterarbeid): finner støv i infrarødt, der bildet ikke vises. Den starter på for nye Coolscan-skanninger, unntatt Kodachrome. S/H hoppes over: bildet vises også i infrarødt. Kanalen kommer fra TIFF- og DNG-skanninger med fire kanaler eller en `_IR`-fil ved siden av skanningen: en TIFF, eller RAW-filen fra en kameraskanning.
*   **Metode** (16-biters fargeskanninger i TIFF): **ICE** renser som Nikon Scan. Den er laget for Coolscan, så sammenlign med Standard på andre skannere. Kontroller Kodachrome, der den kan slette fine detaljer. **Standard** er NegPys egen reparasjon, som hopper over Kodachrome.
*   **ICE-terskel**: lavere fjerner svakere støv, høyere beholder mer korn. **Fin ICE** bygger opp nesten hele bildet på nytt. **IR-terskel** (Standard): lavere finner flere.
*   **Lege**: klikk på et merke, eller mal over et hår eller en ripe, for å reparere det. NegPy bygger området under penselen opp på nytt fra lignende film i nærheten, med korn. Hold penselen nær feilen.
*   **Ripe**: klikk punkter langs en ripe eller et hår, og trykk så Enter.
*   **Linje**: klikk én gang på en lang, rett ripe, så finner og reparerer NegPy hele linjen. **Linjefølsomhet**: lavere finner svakere linjer.
*   **Penselstørrelse**: også `Alt`+rulling på bildet.
*   **Klon**: kopierer film fra et annet område over en feil som Lege ikke kan rette. Det første klikket (eller `Alt`-klikk) velger kilden; mal så. **Angi kilde** velger en ny. **Tilpass tone** henter lysheten og fargen rundt feilen. **Styrke** angir hvor mye den dekker, **Mykning** hvor myk kanten er.
*   **Angre siste** og **Fjern alle** fjerner manuelle reparasjoner. Med et retusjverktøy på peker du på en og trykker `Delete` eller `Backspace`, eller høyreklikker den, for å slette den.

<!-- panel:finish src:0e98fdde -->
### 7.2 Etterbehandling: vignett, negativholder, kant

Hvordan kopien presenteres. De andre glidebryterne for hver effekt vises når den første glidebryteren ikke er 0.

*   **Vignett**: **Etterbelysning** gjør kantene mørkere (positiv) eller lysere (negativ). **Størrelse** angir hvor langt den når. **Rundhet** går fra rund (0) til formen på kopien (1).
*   **Filet negativholder**: **Bredde** tegner en grov svart ramme rundt bildet, slik en negativholder i mørkerommet som er filt bredere, gjør. **Ruhet**, **Lysspredning** (en grå glød utenfor rammen) og **Hjørner** former den.
*   **Kant**: **Bredde** legger et passepartout rundt kopien. **Vekt nederst** gjør den nedre kanten bredere, som på et passepartout til innramming. **Farge**: **Papirhvitt** tilpasser seg papiret, **Egendefinert** bruker en farge du velger.

<!-- panel:phone_preview src:257baf3f -->
### 7.3 Rullnotater

Viser hva rullfilen sier om opptaket. Det vises under fanene i Bilde-fanen når rullen har rullnotater (§10.9).

*   **Bilde**: bildet i rullfilen som hører til denne skanningen. Velg et annet bilde hvis skanningen passet feil, eller **Ingen**.
*   Under står lukkertid, blender, ISO og eksponeringskompensasjon.
*   **Last inn målepunkter**: fester punktene du målte på de planlagte sonene (§3). Dra en nål som bommer på motivet.
*   Med telefonbildet sammenligner du kopien med motivet. De nummererte merkene er punktene du målte. Dra linjen over panelet for å gjøre bildet større.

<!-- panel:favourites src:fa8109e1 -->
### Favoritter

Glidebryterne du bruker mest, på ett sted. De er de samme kontrollene som på sine egne kort.

*   **Rediger favoritter** (glidebryterikonet i kortets overskrift): slå på glidebrytere til venstre, dra dem i rekkefølge til høyre, og klikk **Bruk**.

<!-- panel:presets src:dddcf470 -->
### Forhåndsinnstillinger

Lagrede innstillinger du kan bruke på andre bilder.

*   **Bruk…** (eller dobbeltklikk en forhåndsinnstilling): bruker den valgte forhåndsinnstillingen på dette bildet, de valgte bildene eller hele rullen. Uten et åpent bilde setter den bare innstillingene som følger med til neste fil du åpner.
*   **Lagre…**: velg hvilke av de gjeldende innstillingene som skal beholdes som en ny forhåndsinnstilling. En forhåndsinnstilling kan inneholde innstillingene for Beskjæring og Optikk med flatfeltprofilen, men aldri beskjæringen, rotasjonen eller speilvendingen av ett bilde. Uten et åpent bilde beholder den innstillingene som følger med til neste fil du åpner.
*   **Penn** og **Papirkurv**: rediger eller slett den valgte forhåndsinnstillingen.

<!-- panel:work_prints src:6d4f4720 -->
### Arbeidskopier

En **arbeidskopi** er en versjon av dette bildet som du beholder under et navn, som prøvekopiene på veien mot den ferdige.

*   **Lagre arbeidskopi…** (`Ctrl+Shift+S`) beholder den gjeldende redigeringen.
*   **Klikk** en arbeidskopi for å bruke den. `Ctrl+Z` går tilbake.
*   **⋮** eller høyreklikk: **Sammenlign med denne versjonen**, **Eksporter denne versjonen…**, **Gi nytt navn…** eller **Slett…**. **Sammenlign med denne versjonen** åpner **Før / etter** med arbeidskopien til venstre.
*   **Last inn metadata** (av i starten): gjenoppretter også metadataene som er lagret med arbeidskopien.

<!-- panel:edit_history src:59f9ee38 -->
### Redigeringshistorikk

Hver endring du har gjort, den nyeste øverst (de siste 100). **Nå** markerer den gjeldende tilstanden; etter en angring vises senere trinn som **Angret** til neste redigering. Klikk et trinn for å gå tilbake til det. **⋮** eller høyreklikk → **Eksporter denne versjonen…** eksporterer en tidligere tilstand. **Sammenlign med dette trinnet** åpner **Før / etter** med det trinnet til venstre, på den gjeldende beskjæringen din. Trykk `\` for å lukke den.

<!-- panel:film src:5697c73c -->
### 10.1 Oppsett

Hva filmen er, og hvordan du skannet den. Disse valgene bestemmer hvilke kort og kontroller som vises.

*   **Farge / S/H / Dias**: fargenegativ (C-41), en svart-hvitt-kopi, eller dias (E-6 og lignende). S/H kopierer ethvert negativ i svart-hvitt. For et fargenegativ gir kortet Filtrering da et kontrastfilter.
*   **Positiv** (bare Dias): for en fil som allerede er et positiv, for eksempel en skannet kopi eller en eksport fra en annen app. NegPy hopper da over invertering og lysmåling. Et dias som ikke er en kamera-RAW, for eksempel en TIFF, JPEG, JXL, en skanner-DNG eller en skanning fra Pakon, Noritsu, Coolscan eller Flextight, starter som Positiv. En HDR-sammenslåing eller sammensying av slike filer starter også som Positiv. For en falmet skanning bruker du kortet Fargegjenoppretting.
*   **S/H-dias** (bare Dias): viser diaset i svart-hvitt, for svart-hvitt reversalfilm som Scala. Et fargedias får da filteret.
*   **Koding** (positiv TIFF): hvordan verdiene koder lys. **Auto** leser filens ICC-profil, og ellers lineær over 8 bit og sRGB ved 8 bit. **Lineær** er lineære utdata fra en skanner, for eksempel Nikon Scan med fargestyring av. **2.2** er gamma 2,2 i Adobe RGB-primærfarger. Velg Lineær eller 2.2 for å passe skannerprogramvaren.
*   **Skannet med** (fold): hvordan du skannet dette bildet.
*   **Kamera / Filmskanner**: hva dette bildet ble skannet med, lest fra filen til du velger noe. Et valg angir også skanneren i fanen Skann. Uten et åpent bilde setter det opp neste skanning.
*   **Hvitt lys / Smalbåndslys** (ikke for et S/H-negativ): lyset bak negativet, for eksempel en lysboks (hvitt) eller en Scanlight (smalbånd). Et valg er også lyset for nye filer.
*   **Hvitbalanse** (kamera): **Kamera-WB** bruker kameraets hvitbalanse. **Lineær RAW** dekoder nøytralt, for smalbåndslys. Kamera og Lys stiller den inn.
*   **Bruk på hele rullen**: gir hvert bilde på rullen valgene til dette bildet.
*   **Autoroter rullen**: snur alle bildene rett vei (§4.2).

Hvert bilde beholder sine egne valg, så en rull kan blande bilder fra kamera og filmskanner. Et valg endrer de valgte bildene og beholder et kopipapir du har valgt selv.

Et kamera viser RAW-dekoding og Optikk. Med smalbåndslys viser det også Trichrome og Kalibrering.

<!-- panel:assembly src:399d592c -->
### 10.2 Bildesammensetning

Hvordan filer blir til bilder. Hver rull beholder sine egne innstillinger her.

#### Trichrome

For et kamera med smalbåndslys som tar tre bilder av hvert bilde: rødt, grønt og blått.

*   **Trichrome-modus**: slår de tre opptakene sammen til ett fargebilde. Opptakene grupperes etter opptakstid (eller filnavn), så ta de tre opptakene av hvert bilde rett etter hverandre. Opptak som ikke grupperes, blir værende hver for seg.
*   **Slå sammen eksponeringer (Trichrome)** (ikonet med piler som møtes, eller høyreklikk): velg de tre opptakene av et bilde for å slå dem sammen. NegPy finner hvilket opptak som er rødt, grønt og blått.
*   **Rediger Trichrome…**: velg de tre opptakene av det gjeldende bildet selv. **Juster kanaler** retter dem inn mot hverandre for å fjerne fargekanter. **Del opp Trichrome** (ikonet med piler som skilles, eller høyreklikk) skiller dem igjen.
*   **Slå sammen bilde til TIFF-negativ…** (høyreklikk): lagrer en triplett eller en sammensying som én TIFF ved siden av den første kildefilen, med redigeringen. Et alternativ flytter kildefilene til papirkurven.

#### Halvformat

**Halvformatmodus** deler hver skanning i to bilder, for halvformatkameraer. Hver halvdel har sin egen redigering. Hver rull beholder sin egen innstilling. Når ingen rull er åpen, gjelder den for bilder som ikke er i noen rull, til **Last ut alle**, og **Åpne forrige økt på nytt** beholder den. Den er nedtonet mens et bilde fra en rull er lastet inn, fordi det bildet følger sin egen rull.

*   **Juster…**: dra den hvite boksen for å beskjære og den oransje linjen for å angi delingen. **Delingsretning** og **Snittykkelse** angir mellomrommet, **Oppdag automatisk** finner dem igjen, og **Bruk** lagrer til dette bildet, utvalget eller alle bilder.
*   **Oppdag alle**: finner delingene i hver skanning på nytt.
*   **Del opp** (på et delt bilde): gjør det til ett bilde igjen og sletter redigeringene av begge halvdelene.

Høyreklikk en halvdel for **Juster delingen for dette bildet…** og **Tilbakestill delingen til rullens standard**. Når du slår av halvformat, blir redigerte halvdeler stående side om side som et **diptyk**; slå det på igjen for å redigere dem.

<!-- panel:baseline src:ebbcb8c7 -->
### 10.3 Rullanalyse

Måler hele rullen én gang og deler resultatet, så bildene fra én film kopieres likt. NegPy måler rullen og hver scene etter hvert som bildene kommer inn, og på nytt etter en endring av beskjæring eller lysmåling. Ingen bilder bruker et grunnlag før du slår på et gjennomsnitt.

*   **Bruk gjennomsnitt**: høyreklikk en av de tre for å slå hvert gjennomsnitt på eller av. **Luma** bruker rullens svart- og hvitpunkt, **Farge** rullens fargebalanse, og **Fargestikk** (fargenegativer) rullens gråbalanse for fjerning av fargestikk. Med Fargestikk på beholder et bilde tatt under et annet lys noe av det lyset, som på en Frontier-kopi. Et magentastikk blir værende, et varmt eller grønt stikk blir delvis værende, og et blått stikk forsvinner. Med Luma og Farge på kopieres rullen jevnt; med begge av måles hvert bilde for seg.
*   **Grunnlag** (linjen under gjennomsnittene): viser hvor grunnlaget kom fra (rull, scene eller bilde). Den advarer når det ikke finnes noe, når det er utdatert, eller når fargen i dette bildet er langt fra gjennomsnittet.
*   **Analyser rull**: måler hvert synlig bilde utenfor en scene, lagrer gjennomsnittet som rullens grunnlag og slår på gjennomsnittene for rullen og de nye bildene. Den beskjærer først bildene som venter på Autobeskjær. Bilder som er langt fra resten, utelates og beholder sine egne.
*   **Annet grunnlag** (fold): **Bruk dette bildet** gjør dette bildets egen måling til rullens grunnlag; Fargestikk slås av. **Annen rull** tar en annen rulls lagrede grunnlag.
*   **Scener**: grupper av bilder med sitt eget grunnlag ([Scener](#scenes)). Klikk en scene for å velge bildene i den. Menyen **⋮** har **Analyser scene…**, **Gi scenen nytt navn…** og **Slett scene…**.
*   **Oppdag**: finner gruppene av bilder under et annet lys enn rullen og viser dem på lysbordet. Hver gruppe venter under scenene dine. For å endre en gruppe drar du bilder til en annen gruppe, eller til et bilde uten scene for å utelate dem; høyreklikk › **Scene** gjør det samme. Gi gruppen et navn, og **Godta** den som en scene med eget grunnlag, eller **Forkast** den.

<!-- panel:process src:dbdec75e -->
### 10.4 Lysmåling: negativ → positiv

For å gjøre et negativ om til et positiv måler NegPy de mørkeste og lyseste delene (svart- og hvitpunktet) og fargen på filmen. Disse kontrollene angir hva den måler.

*   **Mål alene**: tar dette bildet, eller hvert valgte bilde, ut av gjennomsnittet for rullen eller scenen og måler det for seg, fra den gjeldende beskjæringen.
*   **Tegn område**: tegn et område, så måler NegPy bare det området. Dobbeltklikk innenfor eller trykk `Enter` for å bekrefte, og `Esc` setter tilbake området du hadde før. **×** fjerner det.
*   **Analysebuffer**: ser bort fra en kant rundt bildet ved måling, så filmkanter og holdere ikke teller med.
*   **Klipping**: hvor mye av kopien som er helt svart eller helt hvit.
*   **Lås grenser**: beholder svart- og hvitpunktet for dette bildet, selv når beskjæringen eller rullanalysen endres.
*   **Luma-områdeklipping** (fold): hvor stramt svart og hvitt settes. Positiv gir mer kontrast, for tette eller tåkete negativer. Negativ beholder flere detaljer i skygger og høylys.
*   **Fargeklipping** (fold): hvor stramt fargebalansen settes.
*   **Dmin** / **Dmax** (folden Velg selv): for et bilde som NegPy måler dårlig. Klikk **Dmin**, og så filmbasen eller den dypeste skyggen, for å angi svartpunktet. Klikk **Dmax**, og så det lyseste høylyset, for å angi hvitpunktet. Hver **×** fjerner sitt eget punkt. Begge er av mens bildet kopieres etter rullens gjennomsnitt.

Et **dias** trenger ingen invertering: tonekontrollene former bildet direkte. Autotetthet og autogradering starter av; slå dem på for et falmet dias. På et dias angir Tegn område området som Beregn, Fjern flekk, Fjerning av fargestikk, Autotetthet og Autogradering måler. Tegn det før du klikker Beregn. Med Lightroom-begreper er Eksponering lik Kopitetthet (lavere er lysere), Kontrast lik ISO-R-gradering, og Skygger og Høylys lik Skyggetetthet og Høylystetthet.

<!-- panel:fade src:df17e8d2 -->
### 10.5 Fargegjenoppretting: falmede dias

Gir et falmet dias fargelagene tilbake. Kortet vises bare for dias.

*   **Beregn**: angir Gråmiks og overlevelsesglidebryterne.
*   **Gjenopprett tonevidde** (ikonet ved Beregn): på, angir Rød overlevelse ut fra bildets tonevidde, og Beregn beholder den.
*   **Rød overlevelse**: hvor mye rødt fargestoff som er igjen. Senk den til kontrasten kommer tilbake. Med Gjenopprett tonevidde på beholder den endringen din hver gang den angir rødt på nytt.
*   **Grønn overlevelse** / **Blå overlevelse**: det samme, målt mot rødt.
*   **Fjern flekk**: gjør gulnede klare områder hvite og kjører Beregn på nytt. Slå det på når Beregn foreslår det.
*   **Gråmiks**: endrer hvilke grå toner Beregn stoler på. Dra den hvis fargene ser feil ut.
*   **Crossover**: fjerner en fargeforskyvning mellom skygger og høylys. Dra den på hvert bilde, eller del ett bildes crossover med Del Crossover.

Gruppen Rull nederst på kortet virker på hvert bilde på rullen:

*   **Beregn rull**: leser hvert dias på rullen, eller de valgte, og gir hvert bilde samme overlevelse og Gjenopprett tonevidde. Dias som leses ulikt, for eksempel i innelys, holdes utenfor målingen, men får resultatet. Hvert bilde beholder sin egen Crossover.
*   **Del Crossover**: måler crossoveren i dette bildet og gir den til hvert bilde, med dette bildets styrke. Bruk et bilde med tydelige gråtoner i lyse og mørke områder, for eksempel en vei og hvite klær. Rullehintet kan foreslå ett.

<!-- panel:demosaic src:b8aa5bcb -->
### 10.6 RAW-dekoding

Hvordan en kamera-RAW-fil gjøres om til piksler. Vises for et kamera.

*   **Forhåndsvisning** / **Eksport**: demosaikkmetoden, som fyller inn fargene hver sensorpiksel ikke kan se. **Auto** er raskt på skjermen og bruker **NegPy** ved eksport. **NegPy** er laget for filmskanninger og gir renere farge i kornet. **VNG** er jevn og **PPG** rask. **DCB** og **DHT** beholder flere fine detaljer, men kan gjøre korn om til mønstre. **AAHD** mykner kanter. Bare metodene i din LibRaw-versjon vises.
*   **Gjenoppretting** (dias): gjenoppbygger utbrente høylys i en kamera-RAW. **Blanding** passer sol og himmel. **Rekonstruer** er sterkere, men kan gi feil farge. Et nytt bilde fra filmskanneren starter med Gjenoppretting av. En advarsel vises under Gjenoppretting når bildet har klippede høylys, som kan bli rosa.

<!-- panel:optics src:33b2d330 -->
### 10.7 Optikk

Korreksjoner for objektivet og lyset, de samme for hvert bilde du skanner med dette oppsettet. Vises for et kamera.

#### Objektivkorreksjon

*   **Innebygd**: bruker filens egen objektivkorreksjon (DNG, Sony ARW, Panasonic RW2). **Forvrengning** retter opp buede linjer og **CA** fjerner fargekanter. Angi det før du beskjærer eller retusjerer.
*   **Forvrengningskorreksjon**: retter opp linjer som buer utover (positiv) eller innover (negativ). Bruk filmkanten som en rett linje å gå etter.

#### Flatfeltkorreksjon: jevn ut lyset

Fjerner ujevnt lys, for eksempel mørkere hjørner, med et bilde av den bare lyskilden.

*   **Profil**: **+** lagrer et bilde av det bare lyset som en navngitt profil. Papirkurvknappen sletter den, og hvert bilde som bruker den, mister korreksjonen sin.
*   **Bruk flatfelt**: bruker den valgte profilen på denne rullen.
*   **Kontroller flatfelt**: viser hvor godt profilen jevner ut sitt eget bilde. Jevnt grått er bra; et bånd eller en flekk viser hvor den avviker.

Et bilde beholder sin egen profil med mindre det følger rullen, så hvert lys og filmformat kan ha én. Et nytt kamerabilde, eller et kamerabilde der profilen mangler, får den siste profilen du valgte på et kamerabilde. Et nytt bilde fra filmskanneren starter uten Optikk-korreksjoner. Med Filmskanner valgt vises dette kortet bare på et bilde som har en korreksjon.

<!-- panel:sensor src:5722a58e -->
### 10.8 Kalibrering: farger fra skanneoppsettet ditt

Korrigerer fargefeil som kommer fra lyset, kameraet og filmen din.

**Sensorkrysstaleprofil** (én eksponering under smalbåndslys, lineær RAW): fjerner fargen som lekker mellom sensorens kanaler. Kjør **Rullanalyse** på nytt etter en endring.

*   **Profil**: sensorkrysstaleprofilen. Dine egne `.toml`-profiler legges i `<Documents>/NegPy/sensor/`.
*   **Metode**: **To skalaer** (standard) fjerner lekkasjen uten prikker. **Lineær** er nøyaktig, men sterke farger kan bli prikkete. **Tetthet** gir ingen prikker, men gjør sterke farger litt mattere.
*   **Kalibrer**: lager en profil fra tre bilder av det bare lyset (rødt, grønt, blått), fra filer eller et tilkoblet kamera (se CAMERA_SCANNING.md).

**Krysstale** (fargefilm): fargestoffene i filmen, lyset ditt og sensoren din blander fargene litt, og en matrise skiller dem igjen. Kjør **Rullanalyse** på nytt etter en endring.

*   **Matrise**: matrisene for denne filmtypen. En *(omtrentlig)* matrise kommer fra et datablad. Dine egne `.toml`-filer legges i `<Documents>/NegPy/crosstalk/` (se CROSSTALK.md). Glidebryterknappen åpner redigeringsverktøyet; **+** lager en ny matrise. NegPy har ingen medfølgende matrise for dias.
*   **Styrke**: hvor mye av matrisen som brukes.
*   Fargeprøveknappen åpner **Mål fra kart** (fargenegativer): den måler en matrise fra et ColorChecker 24, SpyderCheckr 24 eller DKC-Pro fotografert på filmen. Dra de fire prikkene til hjørnefeltene.

**Justering av fargetone** (kamera med smalbåndslys): dreier alle fargetoner, for et lys som gjør gult oransje eller grønt olivenfarget. Behold 0 for hvitt lys. I motsetning til sensorprofilen virker den også på dias.

<!-- panel:nfr_roll src:9f65149b -->
### 10.9 Rullnotater

Knytter rullen til en [NFR](https://github.com/MatthiasToberer/nfr-format)-fil (Negative Film Roll) av versjon 1, det åpne formatet som filmloggapper som Negativicer skriver. Kamera, objektiv, film, fremkalling, eksponering, dato og GPS-posisjon fyller da de tomme metadatafeltene for hvert bilde.

*   **Importer…**: velger `.nfr`- eller `.nfr.json`-filen, eller en eldre `.negativicer`-fil. Last inn skanningene av rullen først.
*   Linjen øverst nevner filen og teller skanningene som fant et bilde.
*   **Pass etter**: hvordan en skanning finner bildet sitt. **Filnummer** bruker tallet på slutten av filnavnet. **Rekkefølge** bruker rekkefølgen på filnavnene. **Automatisk** prøver tallet først, så rekkefølgen. Bruk **Rekkefølge** når navnene slutter med en teller fra kameraet.
*   **Første bilde**: bildet til den første skanningen, for **Rekkefølge**. Still det når rullen starter med bilder du ikke skannet.
*   **Målte lukkertider**: legger kameraets målte lukkertid til hver eksponering når filen har en.
*   **Fjern notater…**: løser rullen og tømmer verdiene notatene fylte inn. Verdier du skrev inn, blir stående.

<!-- panel:metadata_gear src:1940cf12 -->
### Film og utstyr

*   **Kamera / Objektiv / Filmtype**: velg fra ditt eget utstyr (fanen **Mitt utstyr**). **Annet…** åpner hele den innebygde katalogen.
*   **Filmformat**: filmstørrelsen, for eksempel `35mm`, `120` eller `4×5`. En filmtype fyller det ut.

<!-- panel:metadata_capture src:f0ad09b0 -->
### Opptak

*   **Bilde**: bildenummeret. Filnavn kan bruke det (`{{ frame }}`). Når det er tomt, gir en fil med et navn som `Roll001_Frame012` bilde 12.
*   **Sekvens…**: nummererer de valgte bildene, eller hele rullen, i filmrekkefølge. Angi start, trinn og retning; **Hopp over forkastede bilder** utelater forkastede.
*   **Dato**: når du tok bildet, som `1998`, `1998-07`, `1998-07-14` eller `1998-07-14 16:30`.
*   **Sted**: nålknappen åpner et kart. Du kan også lime inn koordinater eller en kartlenke. Kartet bruker OpenStreetMap.
*   **Tidssone**: sonen klokken var stilt på da bildet ble tatt. Tom bruker sonen til stedet, som feltet viser. Skriv inn en sone som `Europe/Berlin` for å velge en annen. Eksporten skriver UTC-forskyvningen for opptaksdatoen, slik at bildeapper sorterer bildet sammen med bilder fra telefonen.
*   **Tildel opptakstider** (klokkeknappen): gir de valgte bildene, eller hele rullen, en dag, et tidspunkt i filmrekkefølge, en tidssone og et sted. Tidene kan komme fra foto du tok med telefonen samme dag.
*   **Eksponering**: lukkertid, blender, ISO og eksponeringskompensasjon, hvis du vet dem, for eksempel `1/125s f/2.8 ISO 400 -1/3ev`. En kompensasjon er blendertrinn foran `ev`, og summer som `1+2/3ev` legges sammen.

<!-- panel:assign_capture_times src:6ee5fcea -->
### Tildel opptakstider

Gir hvert bilde dag, tid, tidssone og sted, slik at bildeapper sorterer bildene ved siden av telefonfotoene dine.

*   **Valgte bilder** eller **Hele rullen**: bildene som **Bruk** skriver til. De andre vises dempet, men teller fortsatt med.
*   **Bilder og foto** eller **Sammenlign**: rediger bildene, eller sammenlign hvert telefonfoto stort med bildene rundt det.
*   **Forover** eller **Bakover**: bruk **Bakover** når skanneren trakk inn filmen med det siste bildet først.
*   **Foto i S/H**: telefonfotoene dine i svart-hvitt, som filmen.
*   **Filmstripe**: bildene i filmrekkefølge. Klikk på et foto under **Referansefoto**, og deretter på **+** mellom de to bildene du tok det mellom, eller dra det dit. Et foto kan bare stå etter eldre foto og før nyere foto. **Bildestørrelse** angir høyden på bildene.
*   Velg et foto i stripen for å bruke **Flytt** eller **Ta ut av stripen**. Klikk på en linje for å dele rullen der du sluttet å fotografere.
*   **Sammenlign**: fotoet stort mellom to bilder. Piltastene, **Forrige luke** og **Neste luke** flytter det. **Sett inn her** eller `Enter` setter det inn der og viser neste foto, eller tar ut et foto som er satt inn. **Hopp over** lar det stå utenfor.
*   `Mellomrom` eller et dobbeltklikk viser et bilde stort; piltastene går langs stripen.
*   Klikk på et bilde for å redigere det. En verdi satt på et bilde gjelder også for de neste bildene i segmentet, fram til et bilde med egen verdi. **×** fjerner den.
*   **Tid**: en tid bare for dette bildet. **Dag** og **Tidstrinn** gir tid til bildene uten foto i nærheten.
*   **Sted** og **Tidssone**: en valgt verdi går foran. Ellers beholder et bilde stedet sitt, eller tar sted og sone fra nærmeste foto.
*   **Legg til foto…**: legger til telefonfoto (HEIC eller JPEG), eller slipp dem på dialogen. **Fjern foto** tar ut det valgte fotoet.
*   **Forhåndsvisning**: tid, sted og kilde for hvert bilde. **Med telefonfoto** legger til fotoene dine i rekkefølgen fotoapper sorterer dem i.

En rød melding sperrer **Bruk**: angi dagen som mangler, eller sjekk fotoene og retningen. Angre tar tilbake en **Bruk** i ett trinn.

<!-- panel:metadata_process src:06f674a3 -->
### Fremkalling

Hvordan filmen ble fremkalt.

*   **Lagret prosess**: en oppskrift fra Mitt utstyr som fyller ut feltene nedenfor. Når du skriver over et felt, kobles det fra.
*   **Fremkaller** og **Fortynning**: for eksempel `D-76` og `1+1`.
*   **Push / Pull**: fra `Push +3` til `Pull -3`.
*   **Tid** og **Temperatur**: tid som `9:30` eller i minutter, temperatur i °C.

<!-- panel:metadata_scanning src:071b09be -->
### Skanning

*   **Lagret oppsett**: et skanneoppsett fra Mitt utstyr.
*   **Skanning**: hvordan du skannet, eller notater.
*   **Rull**: rullnavnet. Filnavn kan bruke det (`{{ roll }}`). En skanning med kamera eller filmskanner kan fylle det ut. Når det er tomt, gir en fil med et navn som `Roll001_Frame012` rullen `Roll001`. Har filnavnet en annen form, bruker `{{ roll }}` navnet på rullen i biblioteket.

<!-- panel:metadata_preview src:298d661c -->
### Forhåndsvisning av metadata

Kortet øverst oppsummerer hva som legges i den eksporterte filen, og nevner hva som ikke er angitt.

*   **Alle felt**: viser hvert felt som eksporten skriver.
*   **Bruk på rull**: gir hele rullen dette bildets verdier for utstyr, fremkalling og skanning. Knappen vises bare så lenge de skiller seg fra rullen. Dato, sted og eksponering blir hos bildet.
*   **Utled fra mappenavnet** (⋮-menyen): fyller ut tomme felt (kamera, film, ISO, dato) ut fra mappenavnet.
*   **Beskrivelse…** (⋮-menyen): velger feltene som utgjør bildebeskrivelsen (kamera, objektiv, film og ISO i starten).
*   **Beskytt opprinnelige metadata** (⋮-menyen): eksporterer i stedet kildefilens egne metadata uendret.

Kamera, objektiv og film legges i de vanlige EXIF-feltene, og skanneren din i NegPys egne XMP-felt. En stjernevurdering angitt i kameraet blir med.

<!-- panel:gear_items src:1c45c908 -->
### Mitt utstyr

Utstyrslisten din, som brukes av hver utstyrsvelger. **Kategori** velger **Kameraer**, **Objektiver**, **Filmtyper**, **Prosesser** (fremkallingsoppskrifter) eller **Skanneoppsett**. Den lagres i `~/NegPy/gear/`.

*   **+**: kopier et element fra den innebygde katalogen, eller **Legg til egendefinert** for å skrive inn et selv.
*   **Katalog**: vis også de innebygde modellene.
*   **Kopier / Papirkurv**: dupliser eller slett det valgte elementet. Innebygde elementer kan ikke slettes.

<!-- panel:gear_presets src:17a221ff -->
### Forhåndsinnstillinger

Lagrede sett med metadata, for eksempel ett kamera, ett objektiv og én film. De lagres i `~/NegPy/presets/metadata/`.

*   **Bruk på dette bildet**: skriver feltene fra forhåndsinnstillingen til dette bildet; andre felt blir stående.
*   **+**: lagrer metadataene for det gjeldende bildet under et navn.
*   **⋮** eller høyreklikk en forhåndsinnstilling: bruk, dupliser, rediger eller slett den.
*   **Detaljer**: rediger feltene i forhåndsinnstillingen. **Notater** er fritekst.

En filmtype angir formatet, så angi et format som `6×7` etter filmtypen.

<!-- panel:export_presets src:b7511145 -->
### Forhåndsinnstillinger

Lagrede eksportoppskrifter: format, størrelse, farge, mappe og filnavn. Slå på dem du vil ha, så skriver **Eksportforhåndsinnstillinger** hvert bilde én gang per forhåndsinnstilling. **Administrer** redigerer dem. Forhåndsinnstillinger virker ikke med lineært resultat.

<!-- panel:export_alongside src:ef285087 -->
### Ved siden av eksportene

Ekstra filer ved siden av kopien. Hver har en bryter til venstre og en engangshandling til høyre.

*   **Kopieringsnotater**: en merket kopi av bildet med skygging og etterbelysning og kopiinnstillinger, slik en mørkeromskopist tar vare på. **Forhåndsvisning** viser den (`Shift+N`); **Eksporter notater** lagrer den.
*   **Autotetthet / -gradering**: **Bak inn ved eksport** fastsetter den automatiske lysheten og kontrasten for hvert eksporterte bilde, så de ikke endres senere. **Bak inn i rullen** gjør det for hvert synlig bilde nå.
*   **Redigeringssidefiler**: **Lagre ved eksport** skriver en `.negpy`-fil med redigeringen ved siden av hver kilde. **Eksporter sidefiler** skriver dem for alle synlige bilder. Høyreklikk et bilde → **Last inn redigering fra sidefil…** leser en tilbake.

<!-- panel:contact_sheet src:68b2cdfa -->
### Kontaktark

I menyen på pilen til **Eksporter**-knappen. Et kontaktark viser hele rullen som filmstriper på ett papirark, slik en kontaktkopi i mørkerommet gjør.

*   **Kontaktark…**: åpner arket. Dra en kant av papiret for å endre størrelsen.
*   **Filmformat**: 35 mm, 35 mm halvformat eller 120 (med **Bildestørrelse** for 120).
*   **Papir**, **Bredde**, **Høyde** og **DPI**: størrelsen og oppløsningen til arket. Standardpapiret har plass til en rull med 36 bilder.
*   **Rekkefølge**: etter filnavn, etter dato, etter rull og bildenummer, eller etter scene med en ny stripe eller rad for hver scene.
*   **Kopi**: **Som redigert**, eller **Rett prøve**: hele rullen med én eksponering og normal kontrast, så du ser hvilke negativer som er tynne eller tette.
*   **Velg bilder**: klikk et bilde for å utelate det eller sette det tilbake. Forkastede er utelatt i starten.
*   **Kantpåskrift**: produsentens merking langs kantene, for eksempel filmnavnet, bildenumrene og de fargede linjene en filmtype trykker ved perforeringen.
*   **Rulletikett**: rullnavnet, filmen, kameraet og datoen over stripene. Skriv din egen tekst i **Etikettekst** for å skrive den i stedet.
*   **Hvitt papir**: kopierer på hvitt, noe som sparer blekk på en hjemmeskriver.
*   **Filmkanter**: av kopierer bildene stående, hvert i sin egen form, i rader som på lysbordet. Arket har da ingen perforering og ingen **Kantpåskrift**.
*   **Mappe**: mappen for arkene. Tom bruker eksportmappen.

Arkene lagres som `contact_sheet.jpg` (`contact_sheet_1of2.jpg` og videre for en lang rull).

<!-- panel:soft_proof src:fee28ad5 -->
### Prøvetrykk på skjerm

Fanen **Prøve** viser på skjermen hvordan bildet vil se ut når det skrives ut på en gitt skriver og et gitt papir. Den endrer bare forhåndsvisningen, aldri eksporten. Papir kan ikke vise farger like klare som en skjerm, så et riktig prøvetrykk ser mattere ut.

*   **Prøvetrykk på skjerm** (`Shift+P`): slår prøvetrykket på eller av. Mens det er på, viser bildeinfoen under bildet **Prøve** og profilen.
*   **Forhåndsinnstilling**: et lagret oppsett for skriver og papir.
*   **Profil**: skriver- eller papirprofilen. Den følger eksportprofilen til du velger en. En gråtoneprofil gjør forhåndsvisningen grå, så et fargebilde viser da en gul advarsel under bildet.
*   **Hensikt**: **Relativ kolorimetrisk** holder farger som kan gjengis, nøyaktige og klipper resten. **Perseptuell** komprimerer alle farger, noe som passer svært fargerike bilder. **Metning** er for diagrammer og grafikk.
*   **Svartpunktkompensasjon**: tilordner den mørkeste tonen til papirets svart.
*   **Simuler papirhvitt** og **Simuler blekksvart**: viser papirets virkelige hvitt og svart.
*   **Advarsel om fargeomfang**: viser farger skriveren ikke kan gjengi, som grått.
*   **Prøvetrykk i diagrammer**: histogrammene, analysediagrammene og soneoverlegget viser kopien som prøvetrykk. Klipping og klippeoverlegget teller tonene ved papirets eget svarte og hvite.
*   **Skjerm**: profilen til skjermen din, funnet automatisk.

<!-- panel:scan_source src:dbdb5ef5 -->
### Skanner

*   **Skanner**: **Filmskanner** for en egen filmskanner (kortene Enhet, Film og kvalitet og Innramming), eller **Kamera** for et kamera på et reprostativ (kortene Kamera og Forhåndsinnstilling).
*   **Skann**: starter skanningen og blir til **Stopp** mens den pågår. Teksten ved siden av eller under viser hva skanningen skal gjøre, og deretter fremdriften. For et kamera sier den også hva som mangler.

<!-- panel:scan_device src:d184bd18 -->
### Enhet

*   **Motor**: **SANE** (Linux og macOS), **Nikon Coolscan (nkscan)** eller **pyOpticfilm (Plustek)**. Kontrollene følger det skanneren rapporterer.
*   **Enhet**: skanneren; pilene oppdaterer listen. Utmatingsmenyen har **Mat ut nå** og, på en stripe- eller diasmater, **Mat ut når ferdig**, som returnerer stripen etter en satsvis kjøring, eller hvert dias etter skanningen.
*   **Kalibrer** (Coolscan): måler skannerens lys på nytt, som Nikon Scan. Bruk den når skanninger viser striper etter lang tid på. Ta ut filmen først. Det tar omtrent to minutter.
*   **Feilsøkingslogg** (Coolscan): skriver `nkscan.log` i NegPy-mappen. For en feilrapport angir du **Trace**, gjentar problemet og legger ved filen.
*   **Skanneknapp** (Plustek 8100 V2): starter en skanning med knappen på skanneren. En knapp som holdes inne, gjentar ikke skanningen.

NegPy holder macOS og Windows våkne mens den skanner. På Linux slår du av automatisk hvilemodus før en lang rull.

**Plustek**: OpticFilm 8200i SE, 8200i, 8100 V2, 8300i SE, 135i, 7600i v1 og 7600i v2 virker; for andre modeller kan du prøve SANE. 135i skanner bildene i holderen sin. Etter utmating må du trekke holderen ut og sette den inn igjen før neste skanning. På Windows setter du først opp USB-driveren ([PLUSTEK_WINDOWS.md](PLUSTEK_WINDOWS.md)). **Coolscan**: trenger ikke SANE. På Linux krever USB en udev-regel for leverandøren `04b0`.

<!-- panel:scan_quality src:19166f73 -->
### Film og kvalitet

*   **Film**: fargenegativ, S/H-negativ, dias eller Kodachrome. Den styrer bildeoppdaging, måling, om infrarødt tilbys og filmmodusen til hvert nytt bilde.
*   **Filmformat**: bildelengden (35mm, 6×6, 6×4.5 og andre). Det setter også beskjæringsforholdet til hvert nytt bilde. Skjult der holderen bestemmer den.
*   **Oppløsning** og **Bitdybde**: skanningens dpi og bit per kanal.
*   **Skannemodus** (Plustek): **Flerpassering** tar gjennomsnittet av flere skanninger for mindre støy; **Adaptiv multieksponering** kombinerer en kort og en lang eksponering for større omfang, med den lange eksponeringen angitt ut fra hvert bilde; **Fast multieksponering** bruker skannerens ene lange eksponering på hvert bilde, slik SilverFast gjør (8200i SE, 8100 V2 og 8300i SE). 7600i v2 og 8200i tilbyr adaptiv multieksponering, men ikke flerpassering.
*   **Prøver** (Coolscan, Dimage Scan Dual IV): leser hver linje flere ganger, for mindre støy i skyggene. Tregere.
*   **Kvalitetsprofil** (Plustek 8100 V2): velg en profil for fart, mindre støy eller flere detaljer i tett film. Hver profil setter skannemodus, passeringer, prøver og autoeksponering. En endring på en kontroll gir en egendefinert profil.
*   **Infrarød**: **IR** skanner en infrarød kanal, for støvfjerning på kortet Retusj. **ICE** (Coolscan) fjerner i stedet støvet i skanneren. En skanner uten ICE viser én **IR**-bryter. Ikke for S/H. For Kodachrome starter begge av, fordi ICE kan slette fine detaljer der.
*   **Superfin** (Coolscan): skanner én linje per passering. Tregere.
*   **Grain Dissolver** (DiMAGE Scan Elite 5400): flytter skannerens diffusor inn i lysbanen, for mykere korn og jevnere lys. Tregere. Forhåndsvisninger skannes uten den.
*   **Autofokus**, **Autoeksponering** og **Eksponering**: fokus og eksponering på skanneren, før skanningen.
*   **Avansert** (Coolscan): åpner innstillingene nedenfor.
*   **Analog forsterkning** (Coolscan): mer eller mindre skannereksponering enn den målte, i blendertrinn. Pilen åpner **Rød**, **Grønn** og **Blå**, én per kanal.
*   **Lås hvitbalanse** (Coolscan): beholder skannerens egen fargebalanse når den måler. Av måler hver kanal for seg, for størst omfang. Den er på for dias og av for negativer.
*   **Fjern striper** (Coolscan): fjerner de fine stripene som sensorradene kan etterlate når de skanner sammen. Vises bare der skanningen kan ha dem, altså ikke med **Superfin**.

<!-- panel:scan_framing src:945dad86 -->
### Innramming

*   **Bilder**: `1-6`, `1,2,5`, eller tomt for alle. Stripeforhåndsvisningen fyller det ut.
*   **Forhåndsvis stripe…** (stripemater): forhåndsviser hvert bilde, for å plassere og velge bildene. **Forhåndsvis…** (manuell holder): angir ett beskjæringsvindu. **Tøm** tilbakestiller det. **Oppdag bilder** finner bildene på nytt etter at filmen har flyttet seg.
*   **Mål bilde…** (Coolscan): måler eksponeringen på ett bilde og bruker den for hver senere skanning, så alle bildene i en rull samsvarer. **Lås opp** avslutter det. Mål på nytt for hver rull.
*   **Forhåndsskann…** (Plustek): en rask forhåndsvisning av hele området. Dra en beskjæring, så leser neste skanning bare det området.

<!-- panel:scan_camera src:0145e5d1 -->
### Kamera

Skanner med et kamera på et reprostativ, koblet til med USB i **PC Remote**-modus (macOS og Linux; det krever `python-gphoto2`). Med en NegPy **Scanlight** styrer NegPy også lyset. CAMERA_SCANNING.md forklarer oppsettet.

*   **Kamera** / **Lys**: tilkoblingsstatusen. Lyset blir gult når det går varmt. På Linux krever Scanlight at brukeren din er i gruppen `dialout`.
*   **Direktevisning**: et levende bilde fra kameraet. Klikk for å plassere fokusluppen, og fokuser til **Fokusmåler** viser **på topp**. Angi ISO, lukkertid og blender her eller på kameraet. Når den lukkes, går Scanlight tilbake til slik den var før.
*   **Histogram** og **Sebraer**: histogrammet for bildet, og striper på deler som er i ferd med å klippes, i klippefargene som Fargesyn angir.
*   **Måler**: angir lukkertiden slik at den lyseste delen som ikke må klippes (den klare filmen i et negativ, høylysene i et dias), havner like under klipping. Mål før første skanning. Uten en kalibrert forhåndsinnstilling bruker en skanning eksponeringen som er angitt på kameraet, og NegPy spør før den skanner uten lysmåling.
*   **Skann** tar neste bilde og importerer det; **Ta på nytt** (gjør om-pilen) tar det siste bildet igjen. Når en skanning klipper, forteller statuslinjen hvor mye av bildet som ble klippet. I vinduet Direktevisning skanner `Space` eller `S`, og `R` tar på nytt. Med en Scanlight velger **R**, **G**, **B** og **IR** hvilke eksponeringer Ta på nytt gjentar.
*   **Opptaksforsinkelse**: venter før den første eksponeringen, så et ustøtt bord rekker å falle til ro.
*   **La lyset være på** (pæren): lar Scanlight lyse etter hver skanning, så du kan ramme inn neste bilde.
*   **Film** (med en Lento Dock): hva holderen gjør når du klikker Skann. **Neste bilde** flytter filmen ett bilde etter hver skanning. **Hele stripen** skanner hvert bilde og mater så ut stripen; Stopp avslutter det. Ta på nytt flytter aldri filmen. **Mat ut** flytter stripen ut. S-knappen på holderen virker som Skann.
*   **Ta flatfelt**: når en hel stripe er matet ut, fotograferes den tomme holderen og lagres som rullens flatfeltprofil.

<!-- panel:scan_light src:3499cd53 -->
### Forhåndsinnstilling

Vises mens en Scanlight er tilkoblet. En forhåndsinnstilling inneholder lysnivåene og kameraeksponeringen for én type film.

*   **Forhåndsinnstilling**: lyset og eksponeringen for hver skanning. **+** legger til en på tre måter:
    *   **Innebygde forhåndsinnstillinger**: klare til bruk, uten kalibrering: **Hvitt lys**, **Hvitt lys + IR**, **Trichrome** og **Trichrome + IR**. De bruker kameraets eksponering, som måleren angir. Hvitt lys krever en Scanlight med hvit LED (v4, Big Scanlight).
    *   **Kalibrer på filmbasen…**: plasser rektangelet på klar film og kjør den. NegPy finner lysnivåene og lukkertiden.
    *   **Angi selv**: angi glidebryterne selv, og lagre dem så som en forhåndsinnstilling. Uten tilkoblet kamera lagrer den ingen eksponering, og en skanning bruker kameraets egen.
*   **Rød**, **Grønn**, **Blå**, **Hvit**: lysnivåene (0 til 255). **Lys på** slår på lyset for å ramme inn filmen, eller av.
*   **Opptaksmodus**: **Trichrome** tar én eksponering per farge og slår dem sammen; **Én eksponering** tar én eksponering med alle tre fargene på. **Blanding** holder kameraet åpent i Bulb og tenner rødt, grønt og blått etter tur, for én fil. En Trichrome- eller Blanding-forhåndsinnstilling kan bytte mellom de to.
*   **Utløser** (Blanding): hva som holder lukkeren åpen. **USB** bruker kameraets egen bulb-styring. **Kabel** bruker en utløserkabel i Scanlights 3,5 mm-kontakt, for eksponeringer opptil 2,55 s.
*   **Sensorprofil** (Blanding-forhåndsinnstilling uten egen profil): sensorkrysstaleprofilen for skanningene. Skanningen venter på en. Knappen med glassene lager en.
*   **Lag sensorkrysstaleprofil** (Én eksponering eller Blanding): lagrer også en sensorkrysstaleprofil som skanningene med denne forhåndsinnstillingen bruker (se Kalibrering, §10.8).
*   **ISO**, **Lukker**, **Blender**: eksponeringen for forhåndsinnstillingen. En endring gjelder til du velger forhåndsinnstillingen igjen. Måleknappen måler.
*   **IR-lukker** og **Infrarød** (lys med infrarøde LED-er): legger til en infrarød eksponering i hver skanning for IR-fjerning, lagret som en `_IR`-fil som filmstripen skjuler. Det krever et kamera som ser infrarødt (fullspekter eller konvertert) og manuell fokus. Bare fargefilm.
*   **Kanalforsinkelse**: en pause mellom eksponeringene i én skanning eller kalibrering, også før den infrarøde, for kameraer som trenger det.

<!-- panel:scan_output src:70f23d78 -->
### Utdata

Felles for begge skannerne.

*   **Mappe**: hvor skanninger lagres.
*   **Skanninger er**: **Separate bilder** legges i mappen og arver ingen rullinnstillinger, som for en eske med blandede lysbilder. **Én rull** åpner skanningene som en rull, og bildene i den kan dele innstillinger.
*   **Rull** (Én rull): rullens navn og undermappe. La feltet stå tomt for å gjøre selve mappen til rullen. **+** går til neste ubrukte navn (`Roll001` til `Roll002`).
*   Linjen under viser hvor neste skanning lagres. Den advarer når separate bilder ville havnet i en mappe som allerede er en rull.
*   **Ny rull…**: setter opp neste rull i ett vindu. Linjen under viser hva neste rull, eller rullen du skanner nå, starter med. Pennen endrer det. **×** forkaster det før første skanning.
*   **Format** og **Filnavn** (filmskanner): TIFF, eller TIFF (mono) for S/H, og filnavnmønsteret (`{{ date }}`, `{{ seq }}`).

<!-- panel:scan_strip src:582c41f0 -->
### Stripeforhåndsvisning

Viser hele stripen, for å plassere og velge bildene før skanningen. Klikk på et bilde for å åpne det stort til høyre.

*   **Alle**, **Ingen** og nummeret under hvert bilde velger bildene som skal skannes. Et bilde som er av, er mørkt.
*   **Beskjæring**: dra på det store bildet. **Fjern beskjæring** fjerner beskjæringen av dette bildet, og **Fjern beskjæringer** fjerner alle.
*   **Forskyvning** (Bilde): flytter bare dette bildet. Klikk på verdien for å skrive inn en. Den hvite boksen viser bildet NegPy fant.
*   **Forhåndsvis bilde** (øye, stripemater): skanner forhåndsvisningen av dette bildet på nytt.
*   **Forskyvning** (Hele stripen): flytter hvert bilde langs filmen for å rette det inn etter bildene. En gul linje sier fra når den kutter i et bilde.
*   **Avdrift**: en forskyvning som vokser fra bilde til bilde.
*   **Forhåndsvis alle** (stripemater) eller **Oppdag bilder** skanner forhåndsvisningene. **Stopp forhåndsvisning** eller `Esc` avslutter tidlig og beholder bildene som er funnet.
*   **Størrelse** angir flisstørrelsen.
*   **Taster**: i stripen bytter piltastene bilde, og `mellomrom` slår det av eller på. I det store bildet flytter piltastene beskjæringen, `Shift` sammen med dem endrer størrelsen, og `Delete` fjerner den.
*   **Bruk innramming** beholder innrammingen, og **Skann** starter også skanningen. **Avbryt** spør før endringene dine går tapt.
