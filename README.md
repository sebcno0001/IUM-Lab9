# Laboratorium 9 - potok ML w Jenkinsie

Pipeline przygotowuje dane, trenuje model, ocenia jego jakość i zapisuje artefakty jednego przebiegu.

## Zadanie 1 - Data prep i Train

Przygotowanie danych i trening są osobnymi etapami. W `Data prep` tworzony jest zbiór Wine, a w `Train` model korzysta już z gotowego pliku. Taki podział pokazuje w Jenkinsie, czy problem wystąpił podczas zapisu danych, czy dopiero podczas uczenia modelu. Przy jednym wspólnym etapie trzeba byłoby szukać miejsca błędu w dłuższym logu.

```bash
docker build -t ium-lab9:1.0 .
```

## Zadanie 2 - Evaluate z progiem jakości

Etap `Evaluate` oblicza accuracy na zbiorze testowym i zapisuje wynik w `metrics.json`. Przyjąłem próg `0.9`, ponieważ wymaga wysokiej skuteczności, ale pozostawia niewielki margines na różnice wynikające z podziału danych. Niższy próg przepuszczałby wyraźnie słabszy model, a wartość bliska `1.0` byłaby zbyt restrykcyjna dla niewidzianych danych.

## Zadanie 3 - archiwizacja artefaktów

Po udanym przebiegu Jenkins archiwizuje `model.pkl` razem z `metrics.json`. Oba pliki pochodzą z tego samego buildu, dlatego wynik jakości można jednoznacznie połączyć z konkretnym modelem. Sam model nie informowałby, czy podczas ewaluacji spełnił wymagany próg.

## Zadanie 4 - parametryzacja treningu

Parametr `MAX_ITER` określa maksymalną liczbę iteracji regresji logistycznej i jest przekazywany do skryptu treningowego. Wybrałem go, ponieważ wpływa na czas treningu oraz możliwość osiągnięcia zbieżności, więc warto zmieniać go bez edycji Jenkinsfile. Ziarno losowe i podział testowy pozostawiłem stałe, aby wyniki kolejnych buildów były porównywalne.

## Zadanie 5 - celowa awaria jakości

Tymczasowo ustawiłem próg accuracy na `1.1`, którego nie da się osiągnąć, ponieważ maksymalna wartość metryki wynosi `1.0`. Etap `Evaluate` kończy wtedy pipeline błędem. Archiwizacja nie powinna się wykonać, ponieważ model nie spełnia warunku jakości i nie może zostać uznany za poprawny wynik przebiegu.

## Zadanie 6 - przebieg końcowy

Po próbie awarii przywróciłem próg `0.9` i uruchomiłem cały pipeline. W porównaniu z laboratorium 8 proces nie kończy się już na testach i zapisaniu modelu. Teraz osobno przygotowuje dane, trenuje model z parametrem podanym przy starcie, oblicza accuracy, sprawdza próg jakości i archiwizuje model razem z metrykami. Nadal nie wykonuje wdrożenia modelu ani monitorowania jego jakości po wdrożeniu.

## Uruchomienie lokalne

```bash
python -m pip install -r requirements.txt
pytest
python src/prepare_data.py
python src/train.py --max-iter 1000
python src/evaluate.py --min-accuracy 0.9
```
