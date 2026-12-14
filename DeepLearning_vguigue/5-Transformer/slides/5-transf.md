## Transformers

### Introduction
Prbl RNN : récurence empeche la parallelisation $\to$ besoin de trouver une alternative  

**Attention & aggregation VS Diffusion process :**  
softmax des états cachés, on peut en faire une somme pondérée et sortir un résumé de la séquence  
Attention pooling codé avec un Linear (plutot qu'un produit scalaire classique) garanti un passage au batch facile.  

**Question Anwserring :**  
Problème compliqué (Multi-hop : multi-opération), besoin mémoire et "réflexion"  
Probleme de dependance longues (rappel toutes les mots d'un document de 10 pages ... alors que les infos peuvent etre reparti dans tt documents)  

### Architecture  
Dans RNN : le $h_t$ premet bien de traduire unr phrases = on a bien encodé toutes les infos dans l'embedding de sorti  
Transformer : On donne des embeddings en entrée, on produit des embeddings en sorti de même taille :
$$Sortie = \sum_{pondérée} entrée * attention$$  
Mais gros problème : ordre des tokens absolument pas pris en compte dans un transformers. On doit rajouter un **Positional Embedding : PE**  

On fait 3 projections linéaires qui donne 3 matrices de poids :
- Querry :
- Keys :
- Values :

Matrice d'auto-attention issu du produit scalaire entre Clef et Requête.

Il est possible de visualisation le lien de la matrice d'attention et les mots.  
Matrice d'embbeding très diagonale.  

**Token d'agrégation : CLS**  
token ajouté avec les autres tokens (+1), il va servir a capter le sens general de la sequence : Many-to-One  

**Attention multi-tête :**  
L'embeding d'entrée est en fait "n embedding concat", chaque partie passe dans une des n têtes. Chaque tête apprend à reconnaitre un motif de relation entre notre embedding et les autres tokens  

**Feed Forward :**  
???  


**3 types d'architecture :**
- Encoder-Decoder (original = AttentionIsAllYouNeed, ...) : message d'origine, tokens généré $\to$ Cross-attention (avec moins de confiance voir 0 sur les mots générés) donc il est influencé par les predececeur, mais ne les influence pas
- Encoder Only (BERT) : Embedding en entré, embedding en sortie et on branche une tête de classif sur la sortie.
- Decoder Only (GPT) : Pas besoin de classifier quoi que ce soit. On va juste généré du texte (mot par mot)


