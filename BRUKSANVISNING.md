# Facecreator for Football Life 27 – versjon 0.7.2

Gratis, kun til eget bruk. Python + Pillow + numpy. Ingen andre programmer trengs.

## Installer (Windows 10)
1. Installer Python 3.11+ fra python.org (huk av «Add Python to PATH»).
2. Dobbeltklikk `start.bat`. Første gang lager den et eget Python-miljø i mappen `.venv` og installerer Pillow, numpy og MediaPipe (gratis ansiktsgjenkjenning fra Google) der, uten å røre resten av Python-installasjonen din. Deretter starter programmet. Hvis noe går galt: slett `.venv` og kjør `start.bat` på nytt.
   Første gang du bruker «Auto-punkter» lastes en liten modellfil (3,7 MB) ned til `models\`.

## Bilder du trenger
- **Forfra**: rett forfra, kameraet i øyehøyde, jevnt lys uten skygger, nøytralt uttrykk, munnen lukket.
  Stå 1,5–2 m unna og zoom litt inn (ikke ta bildet tett på – da blir nesen for stor og ansiktet «dratt ut»).
- **Fra siden** (valgfritt, men gir riktig nese/hake/panne-profil): helt i profil, samme person, samme uttrykk.

## Raskeste vei
1. Last bildet forfra og trykk **Auto-punkter** under det. 2. Last profilbildet og trykk **Auto-punkter**.
3. Trykk **Finn beste mal...** (eller last en template selv). 4. Zoom inn og dra punkter som bommer (særlig ytre øyekrok i profil, punkt 7).
5. **Hent fra fotoet** eller **Velg farge...** under Hår. 6. **Forhåndsvis hodeform**, juster med **Sculpt...** 7. Eksporter.

Programmet sjekker punktene automatisk og sier fra hvis noe ser feil ut.

## Slik lager du et ansikt (manuelt)
1. **Foto forfra**: klikk de 22 punktene. Teksten øverst sier hvilket som er neste, og en **gul ring i templaten** viser hvor punktet sitter på spillets tekstur.
   - **Musehjul** = zoom, **høyre knapp + dra** = flytt bildet, **høyreklikk** = angre. Knappene + / − / Hele / Angre under bildet gjør det samme.
   - Punkt 16 er **hakebunnen** (nederste punkt på haka), både forfra og fra siden.
   - Øyelokk-punktene (19–22) settes på **kanten av øyelokket mot øyet**, midt på. De sørger for at øynene på teksturen treffer øynene i modellen.
2. **Foto fra siden**: klikk 7 punkter (panne ved hårfestet, neserot, nesetupp, overleppe, underleppe, hakebunn, ytre øyekrok). Det spiller ingen rolle om personen ser mot høyre eller venstre.
3. **Template**: velg `face_bsm_alp.dds` i mappen til en eksisterende spiller med lignende hode, f.eks.
   `...\face\real\14083\sourceimages\#windx11\face_bsm_alp.dds`.
   Punktene i teksturen fylles inn automatisk (standard PES21-layout). Juster dem om nødvendig.
4. **Forhåndsvis tekstur**. Juster blanding, myk kant, kant-utjevning og hudtone.
5. **Hodeform**: trykk **Forhåndsvis hodeform** før du eksporterer. Den viser hodet forfra og fra siden, farget etter hvor mye det er endret (blå = uendret, rød = 10 mm eller mer).
   - «Styrke» (0,7 er standard), «Mykhet» (hvor bredt endringen spres), «Glatting» (demper klikk-unøyaktighet), «Maks mm» (sikkerhetsgrense), «Symmetrisk» (gjør venstre og høyre side like – anbefalt).
   - Programmet sjekker punktene (rekkefølge, venstre/høyre, skjevt bilde) og advarer før eksport.
6. Skriv **spiller-ID** og trykk **Eksporter spillermappe**. Velg en tom arbeidsmappe.

## Viktig: spiller-ID (rettet i 0.7.1)
3D-modellen i `face.fpk` sier hvilken mappe spillet skal hente teksturene fra (`.../face/real/<ID>/sourceimages/`). Før 0.7.1 pekte den fortsatt på malens mappe, så spillet viste **malens** hud, skjegg og øyne, og ikke ditt bilde. Nå skrives din spiller-ID inn i modellen.
**Spiller-ID i programmet må være nøyaktig det samme som navnet på mappen** du legger i `livecpk\...\face\real\`, og det samme som ID-en spilleren har i spillet.

## Presis modus (nytt i 0.7, på som standard)
Programmet finner 478 punkter i ansiktet ditt **og** de samme 478 punktene på selve 3D-modellen til malen (det tegner modellen og kjører ansiktsgjenkjenning på den). Så:
- lages hodeformen ut fra alle 478 punktene (ikke bare 18), og
- fotoet legges rett på det nye 3D-hodet, slik at øyne, nese og munn i teksturen havner nøyaktig der de er på modellen.

Du trenger MediaPipe (installeres av `start.bat`) og en mal fra en face-mappe. Presis modus bruker punktene som MediaPipe finner, ikke punktene du drar på selv. Ta av haken for **Presis modus** hvis du vil bruke dine egne punkter.
**Forhåndsvis hodeform** viser nå det ferdige hodet med tekstur forfra og fra siden.

Hvis malen har skjegg som egen 3D-del, prøver **Fjern skjegg fra mal** også å skjule den.

## Test mange maler (feilsøking)
Dobbeltklikk `test_maler.bat` og velg prosjektfila di. Den kjører 40 tilfeldige maler fra mappene dine gjennom hele programmet (uten å lagre noe) og skriver `maltest_rapport.txt` med OK/ADVARSEL/FEIL for hver mal. Rapporten inneholder ingen bilder, bare mal-ID-er og feilmeldinger.

## Finn beste mal (nytt i 0.6)
Ansiktet blir alltid litt likt templaten det bygges på. Derfor kan programmet velge den malen som passer best til bildene dine:
1. Sett punktene forfra (og gjerne fra siden) først.
2. Trykk **Finn beste mal...**. Vinduet viser hvilke mapper som skannes. Standard er `D:\SP Football Life 2027\SiderAddons\livecpk` og programmets egen `templates`-mappe. Legg til eller fjern mapper (f.eks. bare «Faces» eller «FL26 Regen Faces» hvis det går tregt).
3. Trykk **Søk**. Første gang kan det ta noen minutter med mange ansikter. Svaret lagres i `templates_index.json`, så neste søk går på sekunder.
4. De 8 beste vises med bilde. «form» er hvor ulike ansiktsproporsjonene er (forfra og profil, lavere = likere), «hud» er forskjell i hudfarge. Klikk på en for å bruke den.

**Nøytraliser mal** (under Tekstur) visker ut malens egne rynker, folder og skygger utenfor fotoet, slik at det gamle ansiktet ikke skinner gjennom. 0,5 er standard. Høyt gir et glattere, men litt flatere ansikt.

**Fjern skjegg fra mal** (under Tekstur, standard på) fjerner skjegg og bart fra malen, både fargen og hår-masken i alfakanalen. Spillet farger hår-masken med hårfargen, så uten dette kan malens skjegg dukke opp selv om du er glattbarbert. Sett den til 0 hvis du vil beholde malens skjegg.

**Lagre som egen mal**: når du har laget et hode du er fornøyd med (form + sculpt), lagres det som en ny mal i `templates\<navn>`. Den blir med i «Finn beste mal» og kan brukes som utgangspunkt for nye ansikter. Slik kan du bygge opp ditt eget bibliotek, f.eks. «smalt ansikt», «bred kjeve», «lang nese».

## Sculpt
«Sculpt...» åpner et vindu med skyveknapper i millimeter: nese frem/tilbake, nesetupp, nesebredde, avstand mellom øynene, bryn, munnbredde, lepper, hake frem, hakelengde, kjevebredde og panne. Slipp knappen for å se endringen i forhåndsvisningen. Sculpt kommer i tillegg til formen fra bildene.

## Hår
«Endre hårfarge» farger hårteksturen (`hair_parts_bsm_alp`) og håret som er malt på ansiktsteksturen (bare over øyenbrynene, ikke skjegg). Selve frisyren kommer fortsatt fra templaten – velg en template med lignende frisyre.
Fargen som hentes fra fotoet blir ofte for mørk i innendørsbilder – juster med «Velg farge...».

## Hva du får
```
<ID>\
  #Win\face.fpk              ny hodeform (face_high.fmdl) + tilpasset hår (hair_high.fmdl)
  #Win\face.fpkd
  sourceimages\#windx11\face_bsm_alp.ftex   tekstur fra fotoet (det spillet leser)
  sourceimages\#windx11\face_bsm_alp.dds    samme med mipmaps (for redigering)
  sourceimages\#windx11\*.ftex              øvrige teksturer, kopiert fra templaten
  preview\face.obj                          3D-forhåndsvisning (åpnes i 3D Viewer i Windows)
```
Kopier `<ID>`-mappen til `D:\SP Football Life 2027\SiderAddons\livecpk\Custom Faces\Asset\model\character\face\real\` (eller tilsvarende). **Ta backup av eksisterende mappe først.**

## Hvordan det virker
- Teksturen: fotoet strekkes inn i spillets UV-layout via landemerkene, fargematches og blandes mykt.
- Hodeformen: landemerkene på teksturen slås opp i 3D-modellens UV-er, slik at verktøyet vet hvor øyne, nese og så videre sitter på modellen. Bildet forfra gir bredde og høyde, profilbildet gir dybde. Endringen spres jevnt over hodet (RBF). Hals og bakhode holdes faste, øyeeplene flyttes uten å deformeres.
- `.fmdl` og `.fpk` endres bare tall på plass, så filstrukturen er urørt.

## Kjent / antatt
- Testet mot filene dine (14083): lesing og skriving av .ftex er bit-likt med .dds, og hodeformen endres jevnt i testene. **Ikke testet i spillet ennå.** Selve vinduet er heller ikke kjørt (skymaskinen har ikke Tkinter).
- Skjelettet (bein for øyne og kjeve) flyttes ikke. Ved store endringer kan øyne og munn bevege seg litt feil i animasjoner.
- `face_diff.bin` beholdes fra templaten.
- Alfakanalen (maske for hår, skjegg og bryn) beholdes fra templaten.

## Eget hode (ny, v0.8)

Lager hodeformen helt fra bildene dine i stedet for å låne formen fra en annen spiller.
Malen (her kalt *basis*) gir bare «nettet» spillet krever: skjelett, UV-kart, hull til øyne/munn og materialer.

Slik gjør du det:
1. Last inn **foto forfra** og **foto fra siden**, og trykk Auto på begge (sjekk profilpunktene).
2. Last inn en basis (face_bsm_alp i en face-mappe). Hvilken spiller spiller liten rolle for formen.
   Testet: 107985, 108402, 170374 og 170416 gir renest resultat. 126677/140865 kan få en mørk stripe ved øret.
3. La «Bruk Eget hode» være på. Trykk **Vis 3D** for å se hodet forfra, skrått og fra siden.
4. Eksporter som før (Spiller-ID = mappenavn).

Innstillinger:
- **Dybde**: skalerer hvor langt nese/munn/hake stikker frem (1 = som målt).
- **Basisdetaljer**: 0 = bare ditt ansikt, høyere = behold mer av basisens små former (nesebor, lepper).
- **Kinn/ører fra profilbildet**: tekstur på sidene av hodet hentes fra sidebildet (speilet til den andre siden).

Uten GUI (raskt å teste flere basiser):

    .venv\Scripts\python.exe eget_hode.py --forfra foto.jpg --profil side.jpg --basis "D:\...\face\real\108402" --id 123456 --ut out

Nytt i v0.8.1:
- Teksturen lages i 2048x2048 (dobbel oppløsning), også når basisen er 1024.
- **Automatisk kontroll:** Når teksturen er laget, ser programmet på det ferdige 3D-hodet med MediaPipe og måler hvor langt øyne, bryn, nese og munn i teksturen ligger fra formen. Deretter flytter det teksturen så de treffer. Resultatet vises i mm i 3D-vinduet og i `preview/kontroll.txt` (under 1,5 mm = OK).
- Windows 3D Viewer (face.obj) viser ikke gjennomsiktighet. Håret som er malt på hodebunnen i basisen (alfakanalen) kan derfor se hvitt eller flekkete ut der, selv om hårmodellen dekker det i spillet.

Nytt i v0.8.2 (ren tekstur):
- Fotoet forfra legges rett inn i UV-kartet med en glatt warp gjennom alle 478 ansiktspunktene (thin plate spline). Det gir ingen revner, bølger eller hull ved nese, øyne og munn.
- Lyset jevnes automatisk ut mellom venstre og høyre side av ansiktet.
- Profilbildet brukes bare der fotoet forfra ikke ser (ører, tinninger og bak kinnene).
- face.obj har glatte normaler, så hodet ikke ser kantete ut i 3D Viewer.

Nytt i v0.8.3 (glatt form):
- Formen krølles ikke lenger ved nesebor, lepper og øyelokk. Ansiktspunktene festes i trekantene på modellen, og i folder styrer de bare bredde og høyde, ikke dybde.
- **Automatisk formkontroll:** Programmet prøver flere glatthetsnivåer og velger det som gir minst knekte trekanter og fortsatt treffer punktene. Resultatet står i kontroll.txt og i 3D-vinduet.
- Sidene av nesa og kinnene mot ørene får tekstur fra profilbildet i stedet for et utstrakt foto forfra.
- Testet på flere ulike ansikter (lys og mørk hud), ikke bare ett. Det tar 1–3 minutter per ansikt.

Nytt i v0.9:
- **Ingen hvite flekker:** En hudmodell måler hudfargen din i fotoet (kinn, panne og nese). Bare piksler som faktisk er hud tas fra bildene, mens hår, vegg og hvite lysflekker holdes ute. Bryn, øyne og munn beholdes alltid.
- **Samme hudfarge overalt:** Ører, hals og hodebunn fargelegges fullt mot hudfargen i fotoet.
- **Frisyre fra annen spiller:** Trykk «Frisyre fra annen spiller…» og velg en face-mappe (spiller-ID-mappa). Frisyren tilpasses hodet ditt, skjegg-biter i den skjules, og den vises i «Vis 3D». «Basisens frisyre» går tilbake.
- **Hårfarge:** Fargen virker nå på alle hårteksturene (hair_parts_bsm, hair_parts_bsm_alp og hair_bsm_alp), ikke bare én.
- **Anbefalt basis…:** Finner 108402, 170416, 107985 og 170374 i livecpk eller app\templates. Pakk ut basismaler.zip i app\templates hvis du ikke har dem.
- **Normalkart:** face_nrm får porer og hud-detaljer fra fotoet ditt i stedet for basisens.
- **Auto-punkter:** Hårfestet finnes også med hudmodellen, og den laveste av de to metodene brukes. Profilpunkter som ikke stemmer med fotoet forfra hoppes over automatisk, og du får en advarsel.

Nytt i v0.9.1:
- **Håret og ørene sklir ikke lenger av hodet.** Mange frisyrer fra andre spillere har bakhodet og ørene liggende i frisyrefila. Før ble frisyren flyttet etter feil mål, så den havnet bak og over hodet som et «ekstra hode». Nå tilpasses frisyren hodebunnen din rett utenfra og inn, og giverens ekstra hud og ører skjules (ditt eget hode brukes).
- **Basisfrisyrer…:** Seks testede frisyrer som passer på alle egne hoder: snauklipt (170416), kort og krøllete (107985), kort med undercut (140865), kort med sideskill (126677), knute på toppen (170374) og lange dreads (108402). Pakk ut frisyrer.zip i app\templates hvis du ikke har dem i livecpk.
- Skjegg-biter i frisyren samles nå inni hodet, så det blir ingen svarte klatter eller hvite pinner ved haka.

Nytt i v0.9.2:
- **Ingen hvite felt ved hårfestet/bak øret:** Hårfargen ble også lagt på ansiktsteksturen og bleket panna og hodebunnen. I Eget hode farges nå bare frisyren, og fargingen kan aldri gå over i hvitt.
- **Munnen:** Tennene og munnhulen kommer fra spillets felles modell og står fast. Munnlinja holdes nå der den står i basisen, og leppene er lukket, så tenner og svart munnhule ikke stikker fram.
- **Øynene:** Øyeeplene står også fast i spillet, så øynene holdes der øyeeplene er. Formen rundt øynene kommer fortsatt fra bildet ditt.
- **Haka:** Helningen i profilbildet måles nå bare på panne og nese. Før ble en del av hakeformen tolket som helning og fjernet.
- Tips til bilder: Ta profilbildet med hodet rett (ikke haka opp), og bildet forfra i øyehøyde.

Nytt i v0.9.3 (testet i spillet som «B»):
- **Ny standardbasis 58764.** Pakk ut basis_58764.zip i app\templates og velg den med «Anbefalt basis…». Den står først i lista.
- **«Form fra bildene» er 0,4 som standard.** Hodet beholder det meste av basisens form, slik at munn, tenner, øyne og bein i spillet passer sammen. Ansiktet ditt kommer fra teksturen. Med 0 brukes basisens hode helt uendret, og over ca. 0,6 kan munnen begynne å glippe i spillet.
- **Nesa får full form** fra profilbildet (med myk overgang), så den ikke blir for stor fra siden.

Nytt i v0.9.4 – ryddet program (bare det som er testet i spillet):
- Igjen i vinduet: 1. Foto forfra, 2. Foto fra siden, 3. Velg basis (58764 anbefalt), «Form fra bildene» (0–0,6, standard 0,4), «Vis 3D», hårfarge (Hent fra fotoet / Velg farge), Spiller-ID, 4. Forhåndsvis, 5. Eksporter.
- Skjult: den gamle hodeform-metoden, teksturglidere, Sculpt, Finn beste mal, Lagre som egen mal, prosjekt- og punktfiler, frisyre fra andre spillere og basisfrisyrer. Koden ligger der fortsatt, men vises ikke.
- «Hent fra fotoet» for hårfarge bruker nå bare fotoet (ga brunt før) og velger en litt lysere, varmere tone, fordi håret blir mørkere i spillet.
- Ingen advarsel om «ujevne øyne» for 58764 (den var feil – øynene er fine i spillet).

Nytt i v0.9.5:
- **Bare foto forfra:** Profilbildet er valgfritt. Uten det beholder hodet basisens vanlige profil (nese, hake og dybde fra 58764), og ansiktet ditt kommer fra bildet forfra. Med profilbilde får nesa formen fra profilen.

Nytt i v0.9.6:
- **Tre nøytrale basiser** (58764 gjennomsnitt, 170416 langt ansikt, 107985 smalt). «3. Velg basis» setter den som passer best til bildet forfra øverst. Pakk ut basismaler_v3.zip i app\templates.
- **Form per område:** Kjeve, kinn, panne og ansiktslengde følger bildet 80 %. Rundt øyne og munn er det 40 %, fordi spillets øyeepler og tenner står fast der. Glideren styrer begge (0,4 gir 40/60 fra v0.9.8).
- **Roligere hud:** Smilerynker, poser og harde skygger fra bildet dempes. Øyne, bryn og lepper er skarpe. Normalkartet fra bildet er svakere.
- **Frisyre…** er tilbake med fem testede frisyrer (pakk ut frisyrer.zip i app\templates).

Nytt i v0.9.7:
- **Skjeve bilder rettes opp automatisk:** Er hodet litt vridd i bildet forfra (opptil ca. 25°), roteres ansiktet rett før formen lages, så kjeve og kinn blir symmetriske. Siden som vender bort fra kameraet hentes delvis speilvendt fra den andre siden i teksturen.
- **Uten profilbilde** velges helst en basis med normal nese (170416), fordi 58764 har stor nese.

Nytt i v0.9.8:
- **Hårlokker i panna fjernes automatisk:** Mørke lokker over brynene byttes ut med hud fra basisen (farget til din hudfarge).
- **Skygger jevnes ut:** Sterke skygger og lys fra én side trekkes mot et jevnt, symmetrisk lys. Porer og rynker beholdes.
- **Bedre proporsjoner:** Kjeve, kinn og panne følger nå bildet 60 % (ikke 80 %) når glideren står på 0,4, så de passer bedre med øyne og munn.
- **Varsel om bildet:** Er bildet uskarpt, for lite, overeksponert, med sterkt sidelys, åpen munn eller hodet mye vridd, får du en melding «Om bildet: ...» etter forhåndsvisning.

Nytt i v0.9.9:
- **Bredde og lengde:** To nye glidere under «Hode»: «Bredere/tykkere ansikt» og «Lengde» (venstre = kortere). Kinn, kjeve, hake og panne flyttes. Øyne og munn står fast, så tennene ikke synes.
- **Skallet / helt snauklipt:** Under «Frisyre...». Frisyren fjernes og hårbunnen males som hud med litt stubb.

Nytt i v1.0 (3D-modell):
- **3D-ansiktsmodell for dybden:** Programmet bruker nå en AI-modell (3DDFA_V2) som er trent på ekte 3D-skanninger av hoder. Den anslår hvor flatt eller rundt ansiktet er (kinn, kjeve, nese, panne) fra ett bilde forfra. Før gjettet vi dybden nesten likt for alle. Den kjører på din PC uten skjermkort og uten nye programmer. Kan slås av med haken «3D-modell for dybden».
- **Bredde fra bildet:** Kinn, kjeve og tinninger følger bredden i bildet nesten helt (90 %), og 3D-modellen fjerner smil/uttrykk fra omrisset. Øyne og munn står fortsatt fast.
- **Flere bilder (v1.2):** Knappen «+ Flere bilder» tar 1-5 ekstra bilder av samme person, gjerne litt fra siden (opptil ca. 55°). 3D-formen blir snittet av alle bildene. Bilder 15-45° fra siden teller mest, fordi de viser dybden. Fotoet forfra brukes alltid også speilvendt, som gjør formen stabilere selv med bare ett bilde.
- **Frisyrekatalog (v1.3):** «Frisyre...» → «Bygg / oppdater frisyrekatalog» leser frisyrene i alle face-mappene dine (livecpk og app\templates). Etterpå viser «Frisyre...» de 8 frisyrene som ligner mest på håret i fotoet, med «Anbefalt» øverst. En gratis AI fra Google (MediaPipe) finner håret i bildet (modellen, ca. 16 MB, lastes ned første gang).
- **Hårfeste fra bildet (v1.3):** Hårfestet males på huden slik det er i bildet, og hodebunnen får hårfargen fra bildet. Det blir symmetrisk, og tynne lokker i panna tas ikke med.
- **Skarpere små bilder (v1.3):** Er ansiktet lite i bildet (under ca. 700 piksler bredt), gjøres det skarpere og større med AI (Real-ESRGAN, gratis) før teksturen lages. Tar ca. 15-30 sekunder. Kan slås av med haken «Små bilder: skarpere med AI».
- **Symmetrisk hode (v1.4):** Hele hodeformen speiles til slutt, så ører, kinn og kjeve blir like på begge sider (haken «Symmetri»).
- Lisens: vektene er gratis til privat bruk, ikke til salg (se LISENS_3DDFA.txt).

Kjente begrensninger i første versjon:
- Hodets dybde bak ansiktet (avstand nese–øre) og ørene beholdes fra basisen.
- Øyelokk-/munnbeina i face_diff.bin følges ikke ennå (kan påvirke blunking).
- Normalkart (face_nrm) kommer fortsatt fra basisen.

### v1.4.1
- Frisyreforslag: «Anbefalt» vises bare når frisyren ligner minst 45 %. Ligner ingen godt nok
  (f.eks. skallet person), står det en beskjed i stedet, og du velger selv eller bruker Skallet.

### v1.5 – MICA: personlig hodeform
- Hodeformen (dybde, kjeve, nese, hake) kommer nå fra MICA. MICA bruker et ansiktsgjenkjenningsnett
  som kjenner igjen *hvem* personen er, så formen blir mer personlig enn før (3DDFA havnet nesten
  alltid nær et gjennomsnittsansikt). Munn og øyne er fortsatt låst.
- Fila `mica_np.npz` (ca. 60 MB) må ligge i samme mappe som programmet. Pakk ut `mica_vekter.zip` dit.
  Mangler den, brukes 3DDFA som før. Ingen PyTorch trengs: alt kjører i numpy (ca. 3 s ekstra per bilde).
- Flere bilder (+ Flere bilder) brukes også av MICA: identiteten snittes over alle bildene og speilbildene.
- Kommandolinje: `--uten-mica` bruker 3DDFA i stedet.
- MICA og FLAME er bare til ikke-kommersiell bruk (se LISENS_3DDFA.txt).
