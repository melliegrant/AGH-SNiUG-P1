import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from io import StringIO

st.title("Analiza danych IMDB")
st.subheader("Zadanie 1")
st.write("###### `Przedmiot:` Sieci neuronowe i uczenie głębokie")
st.write("###### `Prowadzący:` prof. Jerzy Duda")
st.write("###### `Autor:` Zuzanna Deszcz")

st.header("1. Załaduj dane")
uploaded_file = st.file_uploader("Wybierz plik IMDB-Movie-Data.csv", type="csv")

if uploaded_file is not None:
    # 1. Wczytanie danych - separator ; 
    df = pd.read_csv(uploaded_file, sep=';', engine='python')
    st.success("Plik został poprawnie wczytany ✅")

    # 2. Wyświetl dane
    st.header("2. Wyświetl dane")
    st.subheader("Pierwsze 5 wierszy")
    st.dataframe(df.head())

    st.subheader("Ostatnie 5 wierszy")
    st.dataframe(df.tail())

    # 3. Podstawowe informacje
    st.header("3. Podstawowe informacje")
    st.write("Funkcja `info()`")

    buffer = StringIO()
    df.info(buf=buffer)
    info_str = buffer.getvalue()
    st.text(info_str)

    # 4. Rozmiar zestawu danych (shape)
    st.header("4. Rozmiar zestawu danych")
    st.write("**Kształt danych - liczba wierszy, liczba kolumn:**", df.shape)

    # 5. Duplikacja danych: concat + drop_duplicates
    st.header("5. Duplikacja danych")
    st.write("Rozmiar oryginalnego DataFrame:", df.shape)

    df_dup = pd.concat([df, df], ignore_index=True)
    st.write("Rozmiar po zdublowaniu (concat):", df_dup.shape)

    df_dup = df_dup.drop_duplicates()
    st.write("Rozmiar po usunięciu duplikatów:", df_dup.shape)

    # dalej pracujemy na wersji bez duplikatów
    df = df_dup

    # 6. Nazwy kolumn i zmiana nazw
    st.header("6. Nazwy kolumn")
    st.write("**Aktualne nazwy kolumn:**")
    st.write(list(df.columns))

    df = df.rename(columns={
        "Runtime (Minutes)": "Runtime",
        "Revenue (Millions)": "Revenue_million"
    })

    # wszystkie nazwy na małe litery
    df.columns = df.columns.str.lower()

    st.write("**Nazwy kolumn po zmianie:**")
    st.write(list(df.columns))

    # 7. Sprawdzenie brakujących wartości
    st.header("7. Brakujące wartości")
    missing = df.isnull().sum()
    st.write("Liczba braków w każdej kolumnie:")
    st.write(missing)

    # 8. Usunięcie wierszy z brakami (dropna)
    st.header("8. Usunięcie wierszy z brakami")
    df_dropna = df.dropna()
    st.write("Rozmiar po dropna:", df_dropna.shape)

    # 9. Zastąp brakujące wartościami przychodów (mean + fillna – osobna seria)
    st.header("9. Zastąpienie brakujących wartościami przychodów")
    if 'revenue_million' in df.columns:
        mean_revenue = df['revenue_million'].mean()
        st.write("Średnia wartość revenue_million:", mean_revenue)

        # tworzymy zaktualizowaną serię z wypełnionymi brakami
        revenue_filled = df['revenue_million'].fillna(mean_revenue)
        st.write("Przykładowe wartości po uzupełnieniu:")
        st.write(revenue_filled.head())
    else:
        st.warning("Kolumna 'revenue_million' nie została znaleziona.")
        revenue_filled = None

    # 10. Aktualizuj kolumnę Revenue_million zaktualizowaną serią
    st.header("10. Update kolumny `revenue_million`")
    if revenue_filled is not None:
        df['revenue_million'] = revenue_filled
        st.write("Brakujące wartości w revenue_million po aktualizacji:",
                int(df['revenue_million'].isnull().sum()))
    else:
        st.warning("Nie udało się zaktualizować kolumny 'revenue_million'.")

    # 11. Przegląd statystyk (describe)
    st.header("11. Przegląd statystyk")
    st.subheader("Statystyki dla kolumn numerycznych")
    st.write(df.describe())

    # 12. Analiza gatunku (genre + value_counts)
    st.header("12. Analiza gatunku")
    st.write("`genre` – `value_counts`")
    if 'genre' in df.columns:
        genre_counts = df['genre'].value_counts()
        st.subheader("Częstość występowania poszczególnych gatunków")
        st.write(genre_counts)
    else:
        st.warning("Brak kolumny 'genre'.")

    # 13. Kontrola korelacji (corr)
    st.header("13. Kontrola korelacji (corr)")
    corr = df.corr(numeric_only=True)
    st.write(corr)

    # 14. Ramka danych gatunku i oceny: genre + rating
    st.header("14. Ramka danych gatunku i oceny")
    if {'genre', 'rating'}.issubset(df.columns):
        genre_rating_df = df[['genre', 'rating']]
        st.dataframe(genre_rating_df.head())
    else:
        st.warning("Brak kolumn 'genre' i/lub 'rating'.")

    # 15. Ramka danych wybranych wierszy: pierwsze trzy wiersze
    st.header("15. Ramka danych")
    st.write("Dla pierwszych 3 wierszy:")
    first_three_df = df.head(3)
    st.dataframe(first_three_df)

    # 16. Ramki danych specyficzne dla reżysera: Ridley Scott
    st.header("16. Ramka danych dla reżysera Ridley Scott")
    if 'director' in df.columns:
        ridley_df = df[df['director'] == "Ridley Scott"]
        st.dataframe(ridley_df)
    else:
        st.warning("Brak kolumny 'director'.")

    # 17. Filtruj według roku wydania i oceny
    st.header("17. Filtr według roku wydania i oceny")
    st.write("Filmy z lat 2005–2010, rating > 8, revenue poniżej pierwszego kwartyla.")
    if {'year', 'rating', 'revenue_million'}.issubset(df.columns):
        q1_revenue = df['revenue_million'].quantile(0.25)
        filtered_df = df[
            (df['year'] >= 2005) &
            (df['year'] <= 2010) &
            (df['rating'] > 8) &
            (df['revenue_million'] < q1_revenue)
        ]
        st.write("Pierwszy kwartyl revenue_million:", q1_revenue)
        st.dataframe(filtered_df)
    else:
        st.warning("Brak którejś z kolumn: 'year', 'rating', 'revenue_million'.")

    # --- WIZUALIZACJE ---
    st.header("18. Wizualizacja danych")

    sns.set_style("whitegrid")

    # a) scatter rating vs revenue_million
    st.subheader("a) Wykres punktowy: rating vs revenue_million")
    if {'rating', 'revenue_million'}.issubset(df.columns):
        fig, ax = plt.subplots()
        ax.scatter(df['rating'], df['revenue_million'])
        ax.set_xlabel("Rating")
        ax.set_ylabel("Revenue (million)")
        ax.set_title("Zależność między oceną filmu a przychodem")
        st.pyplot(fig)
    else:
        st.warning("Brak kolumn 'rating' lub 'revenue_million'.")

    # b) histogram rating
    st.subheader("b) Histogram ocen (rating)")
    if 'rating' in df.columns:
        fig, ax = plt.subplots()
        ax.hist(df['rating'], bins=20)
        ax.set_xlabel("Rating")
        ax.set_ylabel("Liczba filmów")
        ax.set_title("Histogram ocen filmów")
        st.pyplot(fig)
    else:
        st.warning("Brak kolumny 'rating'.")

    # c) boxplot rating
    st.subheader("c) Wykres pudełkowy (boxplot) dla rating")
    if 'rating' in df.columns:
        # checking liczby i NaN
        ratings = pd.to_numeric(df['rating'], errors='coerce').dropna()

        fig, ax = plt.subplots()
        ax.boxplot(ratings.values, vert=True, showmeans=True)
        ax.set_ylabel("Rating")
        ax.set_title("Rozkład ocen filmów")
        ax.set_ylim(0, 10)
        ax.set_xticks([])

        st.pyplot(fig)
    else:
        st.warning("Brak kolumny 'rating'.")

    # d) mapa cieplna korelacji
    st.subheader("d) Mapa cieplna korelacji")
    if not corr.empty:
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(corr, annot=True, fmt=".2f", ax=ax)
        ax.set_title("Mapa cieplna korelacji")
        st.pyplot(fig)
    else:
        st.warning("Brak danych numerycznych do obliczenia korelacji.")
else:
    st.info("📂 Załaduj plik CSV, aby rozpocząć analizę.")