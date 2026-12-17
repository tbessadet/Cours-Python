# Tokenisation et embedding
Plusieurs choix d'encodage des données d'entrées, pour les fragmenter et creer des representations.

## Tokenisation 
**Une représentation n'est jamais neutre :** 
- Conserver l'information
- Expliciter plus ou moins finement les régularité (attention le modèle peut se baser sur uniquement des petits détail et ne pas prendre en compte le contexte global)
- Perte d'information lié à l'encodage

**Objectif de la séance :**
1. Connaitre les principaux modes de tokenisation
2. Comprendre comment ils orientent l'apprentissage
3. Identifier les informations perdues ou artificiellement facilités
4. Savoir tester les limites

**La protéine, plusieurs objets à la fois :**
- Séquence d'acide aminé representé en chaine de caractère
- Structure 3D : surface, distance, proximité, contact, forme de repliment (feuillet ...)
- Propriétés : charge, polarité, volume ...

Suivant ce qu'on cherche, on se place plus ou moins finement et pas le même encodage : fonction = large pour les zone active, origne ADN = unité  
- Onehot : permet d'avoir toutes les infos, mais très creux et pas de distance
- Table d'embedding : Apprendre une représentation, permet d'apprendre les proximtés égaement

**Comment choisir un regroupement d'information ?**  
On peut faire des k-mers : regrouper les unités en groupe de k-unités. Attnetion, ca peut prendre bcp de placeen fonction du nombre d'unité existant.  
Mais on peut apprendre le motif : **Byte Pair Encoding (BPE)** : le modèle repere les motifs les plus fréquents, et en faire des paires. Ca peut combiner plusieurs motifs deja combinés, ou un motif avec une unité ... On le fait jusqu'a atteindre la taille de vocabulaire souhaité.
 Une propriété interessante : on va regrouper dans un motif bcp d'unité peut informatives, et peut combines les unités très informatives.  

**Positional Encoding (PE) :**  
Ramener d'une manière la notion de position


### Résumé : Les choix à faire, induisent ce que le modèle apprend facilement ou pas
1. Objet : le format brut des données
2. Token : L'unité choisie pour les opérations (motifs)
3. Encodage : Le format numérique et la granularité
4. Position : Ordre parmi les tokens 

### Biais important :
Un modèle peut fonctionner mais de manière caché être biaisé (utilisation de raccourci dans les données, motifs tronqués par le découpage ...)  
Problème de masquage qui a la forme de l'objet masqué = on perd l'information de la couleur ... Mais on conserve la forme qui trahis ce qu'il y a dessous.  

# Reseau de neuronne
## Espace latent et representation vectorielle
Projection des données d'entrées dans un espace latent de n dimension. On peut y regarder la distance entre les exemples, et voir les propriétés du reseau.  
Dans les premières couches, representations larges, couleurs, formes ...  
Dernieres couches les concepts, objets plus complexes  

**Observer dans l'espace latent :**  
1. Projection
Par ACP ou T-SNE/U-MAP en local  
On peut regarder ca, sans supervision, a plusieurs profondeur du réseau.  
- PCA : 
  - linéaire
  - variance globale
  - interprétable
- T-SNE / U-MAP :
  - non-linéaire, peut capter des relations plus complexes
  - moins interprétable (problème sur longues distances)

2. Clustering
On pourrait aussi faire du clustering (K-means, HDBSCAN, ...)  
Ca permet de faire des groupes dans les données, et après il faut savoir le point commun des groupes (données expertes)  

3. Probing / Détecter une propriété :
Brancher un classifieur à différents niveau (modele entrainé et gelée)  
On peut voir si le modèle, a cette étape, a deja ressorti les propriétées permettant a la classification ...

## Limites des représentations brutes :
Problème de dimensionnalité trop grande, variation parasite entre plusieurs run, interpretabilité questionnable.  

## Trois levier qui influencent l'espace latent
1. Architecture : Nombres de couches, dimensions (goulot), pooling ...
   - différentes échelles, plusieurs en parallèles ...
2. Fonction de perte : relatinon entre exemples
   - Loss auxilière : permet d'avoir une tâche secondaire, sur la sortie ou dans le réseau.
   - Contrastive loss : Dataset en paires proches / paires éloignées : loss sur la distance $\to$ va influencer l'espace latent
   - Triplet loss : 3 points aléatoires ancre, positif, négatif : loss sur la distance qui veut positif plus proche de l'encre que négatif $\to$ va influencer l'espace latent
3. Contraintes : 
   - VAE : prédit une distribution ($\mu, \sigma$) plutot qu'un point. Permet d'avoir un **espace latent continu** et non pas des points. Utilisé pour du génératif : On peut tirer un point dans l'espace continu, alors que si c'est discret, on ne peut tirer que les données de base.

Question centrale : Quelle organisation on veut dans l'espace latent ?

### Sparse auto-encoder (SAE) :
Comprendre la representation dans l'espace latent.  
On part d'un vecteur qui à de l'info compressé, et on le passe dans un espace latent large et parcimonieux.  
Ca va forcer à avoir uniquement que quelque cases qui sont les concepts de base, qui sont actifs rarement.

## Modèles de fondation
**Principe :**  
Entrainé sur des larges données, pas pour une tâche précise, mais de manière à accumuler plein d'info (embedding de qualité)  
Masquage (BERT, ESM, Dino) : on cache des élements, et le modèle les prédit a partir du contexte  (masque, permute, random)
Prédiction du suivant = Auto-regressif (GPT, Evo) : Le modèle prédit le suivant