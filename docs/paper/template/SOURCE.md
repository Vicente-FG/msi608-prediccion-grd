# IEEE Access LaTeX kit (official)

These files are the official IEEE Access LaTeX kit, downloaded without modification from the
journal's *Preparing Your Article* page:

- Source page: https://ieeeaccess.ieee.org/authors/preparing-your-article/
- Zip: `https://ieeeaccess.ieee.org/wp-content/uploads/2026/05/ACCESS_latex_template_20260513-1-1.zip`
- Kit folder: `ACCESS_latex_template_20260513` (13 May 2026)
- Downloaded: 2026-12-20

## Files copied here (47)

`ieeeaccess.cls`, `IEEEtran.cls`, `IEEEtran.bst`, `spotcolor.sty`, `logo.png`, `notaglinelogo.png`,
`bullet.png` and the T1 fonts (`t1-*.pfb`, `t1-*.tfm`, `t1*.fd`, `t1*.map`).

The example article (`access.tex`, `access.pdf`, `access.aux`, `access.log`), the example
figures (`fig1.png`, `equation3.png`) and the author photos (`author1.png` to `author3.png`) of the
kit were **not** copied: they are not needed to compile this manuscript.

## How they are used

`docs/paper/overleaf_upload.zip` contains these files flattened at the root, next to `main.tex`,
so that Overleaf compiles the project without any additional step. In the repository they live in
this folder to keep the paper sources readable; `main.tex` uses `\documentclass{ieeeaccess}`, so a
local build must copy these files next to `main.tex` (or just use the zip).

The class calls `\pdfmapfile`, so the compiler must be **pdfLaTeX** (with BibTeX); XeLaTeX and
LuaLaTeX are not supported by this kit.
