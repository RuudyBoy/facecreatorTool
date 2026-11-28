# Facecreator for Football Life 27 – versjon 0.2

Gratis, kun til eget bruk. Python + Pillow + numpy. Ingen andre programmer trengs.

## Installer (Windows 10)
1. Installer Python 3.11+ fra python.org (huk av «Add Python to PATH»).
2. Dobbeltklikk `start.bat`. Den installerer Pillow/numpy og starter programmet.

## Bilder du trenger
- **Forfra**: rett forfra, jevnt lys, nøytralt uttrykk, munnen lukket, 800 px eller mer.
- **Fra siden** (valgfritt, men gir riktig nese/hake/panne-profil): helt i profil, samme person, samme uttrykk.

## Slik lager du et ansikt
1. **Foto forfra**: klikk de 18 punktene (teksten øverst sier hvilket som er neste). Dra for å justere, høyreklikk for å angre.
2. **Foto fra siden**: klikk 8 punkter (panne, neserot, nesetupp, overleppe, underleppe, hake, ytre øyekrok, kjeve under øret). Det spiller ingen rolle om personen ser mot høyre eller venstre.
3. **Template**: velg `face_bsm_alp.dds` i mappen til en eksisterende spiller med lignende hode, f.eks.
   `...\face\real\14083\sourceimages\#windx11\face_bsm_alp.dds`.
   Punktene i teksturen fylles inn automatisk (standard PES21-layout). Juster dem om nødvendig.
4. **Forhåndsvis tekstur**. Juster blanding, myk kant, kant-utjevning og hudtone.
5. **Hodeform**: «Styrke» (1,0 = som på bildene) og «Mykhet» (hvor bredt endringen spres). «Håret følger hodet» flytter håret sammen med hodet.
6. Skriv **spiller-ID** og trykk **Eksporter spillermappe**. Velg en tom arbeidsmappe.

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
