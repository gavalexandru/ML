Asigurati-va ca aveti instalat Python 3.8+. Pentru instalarea librariilor necesare, rulati comanda: pip install -r requirements.txt.

Instructiuni de rulare:

python preprocessing.py - afiseaza un sumar statistic al setului de date 

python lr1.py - antreneaza modelul de regresie logistica pentru a prezice daca un client care cumpara Crazy Schnitzel va include in cos si Crazy Sauce.

python lr2.py - antreneaza modele individuale pentru toate cele 8 tipuri de sosuri si genereaza recomandari de tip Top-K bazate pe probabilitati.

python ranking.py - executa sistemul de ranking bazat pe algoritmul Naive Bayes pentru a ierarhiza produsele candidate in functie de valoarea asteptata, folosind formula: Score(p∣cos) = P(p∣cos) * price(p)

python generate_plots.py - conceput pentru a automatiza generarea graficelor necesare raportului LaTeX.

Nota: Toate comenzile de mai sus trebuie executate intr-un terminal (Command Prompt, PowerShell sau Terminal Linux/macOS). Asigurati-va ca terminalul este deschis in directorul radacina al proiectului.