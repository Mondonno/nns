NNS / WDI: Sieci neuronowe od podstaw

Otwórz NNS-WDI.tex w Overleaf (wgraj całe archiwum ZIP i ustaw ten plik
jako Main document) lub uruchom lokalnie dwa razy:

  pdflatex -no-shell-escape -halt-on-error NNS-WDI.tex

Potrzebne pakiety: Beamer, TikZ/PGF, Listings, Booktabs, Latin Modern
oraz Babel z językiem polskim. Kompilacja nie uruchamia kodu Pythona.

Źródło projektu: https://github.com/Mondonno/nns
Rewizja: accd2c34041bfc05e33dad6dad0bd5b2f79c3b15

kod/ zawiera oryginalne pliki potrzebne do wglądu w kontekst listingów.
wycinki/ przechowuje fragmenty tych plików wyświetlane na slajdach.
Zachowano numerację oryginalnych wierszy; usunięto tylko wspólne wcięcie,
gdzie było potrzebne. Foldery nie stanowią pełnej kopii biblioteki.

figury/ zawiera przykładowe obrazy i oryginalne metryki JSON z repozytorium
oraz wykres TikZ oparty na tych metrykach. 94,38% i 66,25% pochodzą z JSON,
a 90,55% z opisu innego przebiegu w article/main.tex. Nie wykonywano
ponownie treningu MNIST.
