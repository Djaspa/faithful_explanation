$pdf_mode = 1;
$pdflatex = 'pdflatex -interaction=nonstopmode -synctex=1 -file-line-error %O %S';
$bibtex_use = 2;
$biber = 'biber --validate-datamodel %O %S';
$out_dir = 'build';
$aux_dir = 'build';
$clean_ext = 'synctex.gz synctex.gz(busy) run.xml tex.bak bbl bcf fdb_latexmk fls log out aux toc lof lot';
@default_files = ('thesis_wip.tex');
