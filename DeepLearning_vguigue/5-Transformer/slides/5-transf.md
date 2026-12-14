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


### Pre-training models & training tasks  
FineTuning ou juste tête : Taille des données et Budget indique lequel choisir plutôt.  

**T5 architecture:**  
Modele encoder/decoder mais en multi-tâches. Il va donc y a voir des embeddings qui comprennent les tâches "les questions", et ensuite le contenu de la sequence : "translate English to German : That is good."   


### Exploitation  
**Bert viz :**  
Permet de visualiser les masques d'attention des différentes têtes des couches.  

**tâche de pré-entrainement :**  
Peut importe ce qu'on veut faire apres, on peut commencer a entrainer notre modèle sur une tâche première pour commencer a apprendre.  
Par exemple : est-ce que ces deux phrases se suivent ?  
Le modèles apprend des representations ... Et sera une meilleure base que le hasard pour notre tache (traduction, contexte thématique ...). Avantageux si on a peut de donénes etc...  

#### Différentes techniques de fine-tuning :
**complet ou sortie :**  
Changement de la tête ou reset de tout les poids.  

**Soft-prompting :**  
On rajoute un token dans le dictionnaire d'entrée, représentation de la tâche.  
Necessite peut de nouveau paramètres (taille de l'embedding).   

**LoRA : Low Rank Approximation**  
On part des matrices KQV du transformers figées.  
On prend une nouvelle matrice : $K = K_0 + A_k . B_k$. avec A et B les matrices qui on le gradient a mettre a jour.  
Le point négatif, on paye plus chère en inférence que le modèle d'origine.  

**Care of novelty :**  
