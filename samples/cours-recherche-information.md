# Introduction à la recherche d'information

## Chapitre 1 — Qu'est-ce que la recherche d'information ?

La recherche d'information (RI) consiste à trouver, dans une grande collection de documents, ceux qui répondent au besoin d'information d'un utilisateur. Ce besoin est exprimé par une requête, généralement quelques mots-clés ou une question en langage naturel.

Un système de recherche d'information comporte deux phases. La phase d'indexation, réalisée hors ligne, analyse les documents et construit une structure de données qui permet de les retrouver rapidement. La phase de recherche, réalisée en ligne, compare la requête à l'index et renvoie une liste de documents classés par pertinence.

La pertinence est une notion subjective : un document est pertinent s'il satisfait le besoin d'information de l'utilisateur, et non simplement s'il contient les mots de la requête. Par exemple, pour la requête « soigner un rhume », un document sur les remèdes contre le refroidissement est pertinent même s'il ne contient pas le mot « rhume ».

## Chapitre 2 — L'index inversé

L'index inversé est la structure de données centrale des moteurs de recherche. Pour chaque terme du vocabulaire, il stocke la liste des documents qui contiennent ce terme. Cette liste est appelée liste de postings. Chaque posting peut aussi contenir la fréquence du terme dans le document et ses positions.

La construction de l'index passe par plusieurs étapes de prétraitement :
- la tokenisation, qui découpe le texte en mots ;
- la normalisation, qui met le texte en minuscules et supprime les accents ;
- la suppression des mots vides (stop words) comme « le », « de » ou « et », qui apparaissent partout et n'aident pas à distinguer les documents ;
- la racinisation (stemming) ou la lemmatisation, qui ramènent « mangeons » et « mangé » à une forme commune.

Grâce à l'index inversé, répondre à une requête ne demande pas de parcourir tous les documents : il suffit de lire les listes de postings des termes de la requête puis de les combiner. Pour une requête booléenne « chat ET chien », on calcule l'intersection des deux listes.

## Chapitre 3 — La pondération TF-IDF

Le modèle booléen ne classe pas les documents : un document correspond ou ne correspond pas. Pour classer, on attribue à chaque terme un poids dans chaque document. La pondération la plus connue est TF-IDF.

TF (term frequency) est la fréquence du terme dans le document : plus un terme apparaît souvent dans un document, plus il est représentatif de ce document. On utilise souvent une version atténuée, 1 + log(tf), pour qu'un terme répété 100 fois ne pèse pas 100 fois plus qu'un terme présent une seule fois.

IDF (inverse document frequency) mesure la rareté du terme dans la collection : idf(t) = log(N / df(t)), où N est le nombre total de documents et df(t) le nombre de documents qui contiennent t. Un terme présent dans tous les documents a un IDF nul : il ne permet pas de les distinguer.

Le poids TF-IDF est le produit des deux : tfidf(t, d) = tf(t, d) × idf(t). Exemple : dans une collection de 1 000 documents, si le terme « index » apparaît 3 fois dans le document d et dans 10 documents de la collection, alors idf = log(1000 / 10) = log(100) = 2 (en base 10), et le poids TF-IDF brut vaut 3 × 2 = 6.

## Chapitre 4 — Le modèle vectoriel et la similarité cosinus

Dans le modèle vectoriel, chaque document et chaque requête sont représentés par un vecteur dont chaque dimension correspond à un terme du vocabulaire, avec son poids TF-IDF. Le score d'un document pour une requête est la similarité entre leurs deux vecteurs.

On utilise la similarité cosinus : cos(q, d) = (q · d) / (‖q‖ × ‖d‖). Elle mesure l'angle entre les deux vecteurs et vaut 1 lorsqu'ils pointent dans la même direction. La normalisation par les normes évite qu'un document long soit favorisé simplement parce qu'il contient plus de mots.

## Chapitre 5 — BM25

BM25 (Best Matching 25) est une amélioration de TF-IDF issue du modèle probabiliste. Il apporte deux corrections importantes.

Premièrement, la saturation de la fréquence : au-delà d'un certain nombre d'occurrences, répéter un terme n'augmente presque plus le score. Ce comportement est contrôlé par le paramètre k1, généralement compris entre 1,2 et 2,0.

Deuxièmement, la normalisation par la longueur du document : un document plus long que la moyenne a naturellement plus d'occurrences de chaque terme, donc son score est pénalisé. Ce comportement est contrôlé par le paramètre b, souvent fixé à 0,75. Avec b = 0, la longueur du document n'est pas prise en compte.

BM25 reste aujourd'hui une référence très solide pour la recherche par mots-clés, notamment pour les termes rares, les noms propres et les codes.

## Chapitre 6 — Évaluation d'un système de recherche

On évalue un système à l'aide d'une collection de test : des documents, des requêtes, et des jugements de pertinence établis par des humains.

La précision est la proportion de documents pertinents parmi les documents renvoyés. Le rappel est la proportion de documents pertinents de la collection qui ont été renvoyés. Ces deux mesures sont souvent en tension : renvoyer plus de documents augmente le rappel mais diminue généralement la précision.

La précision à k (P@k) mesure la précision sur les k premiers résultats, ce qui reflète ce que l'utilisateur voit réellement. Le MRR (Mean Reciprocal Rank) est la moyenne, sur toutes les requêtes, de l'inverse du rang du premier document pertinent : si le premier résultat pertinent est en position 2, la contribution est 1/2.

## Chapitre 7 — Recherche sémantique et embeddings

Les modèles par mots-clés échouent quand la requête et le document utilisent des mots différents pour la même idée : c'est le problème du décalage de vocabulaire. La recherche sémantique y répond avec des embeddings : des vecteurs denses, produits par un réseau de neurones, qui représentent le sens d'un texte. Deux textes de sens proche ont des embeddings proches, même s'ils n'ont aucun mot en commun.

Les embeddings des documents sont stockés dans une base vectorielle, qui permet de retrouver rapidement les vecteurs les plus proches de celui de la requête grâce à des index approximatifs comme HNSW.

La recherche hybride combine la recherche par mots-clés (BM25) et la recherche sémantique (embeddings). Une méthode simple pour fusionner les deux classements est la Reciprocal Rank Fusion (RRF) : chaque document reçoit la somme de 1 / (k + rang) sur les différents classements, avec k = 60 en général. La RRF ne nécessite pas que les scores des deux méthodes soient sur la même échelle.

## Chapitre 8 — La génération augmentée par récupération (RAG)

Un grand modèle de langage (LLM) peut répondre à des questions, mais il peut aussi inventer des informations fausses de manière convaincante : on parle d'hallucination. De plus, il ne connaît pas les documents privés d'une organisation.

Le RAG (Retrieval-Augmented Generation) combine un système de recherche et un LLM. Pour chaque question, le système récupère d'abord les passages les plus pertinents d'une base documentaire, puis les fournit au LLM avec la consigne de répondre uniquement à partir de ces passages.

Un pipeline RAG comporte les étapes suivantes : découpage des documents en passages (chunking), calcul des embeddings, indexation dans une base vectorielle, récupération des passages pour la question, puis génération de la réponse. La taille des passages est un compromis : trop petits, ils perdent le contexte ; trop grands, ils diluent l'information pertinente.

Pour évaluer un système RAG, on mesure notamment la fidélité (faithfulness), c'est-à-dire la proportion des affirmations de la réponse qui sont effectivement justifiées par les passages récupérés. Une réponse peu fidèle contient des hallucinations. On mesure aussi la capacité du système à refuser de répondre lorsque l'information n'est pas dans les documents.
