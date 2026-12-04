from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2"
)


documents = [
    "Développement d'une plateforme d'intelligence artificielle",
    "Construction d'un pont autoroutier",
    "Déploiement d'un chatbot pour une mairie",
    "Maintenance des installations électriques",
    "Développement d'un système de reconnaissance d'images",
    "Fourniture de matériel médical",
    "Création d'un assistant conversationnel basé sur un LLM",
    "Rénovation énergétique des bâtiments publics",
    "Analyse automatique de documents par machine learning",
    "Installation de panneaux photovoltaïques",
    "Développement d'un système de recherche sémantique",
    "Travaux de réfection de la voirie"
]

query = "Recherche de marchés publics en intelligence artificielle"

documents_embeddings = model.encode(documents)
query_embeddings = model.encode(query)

def sim_vectorisee(query_embeddings, documents_embeddings):
    doc = []
    # Produits scalaires

    # Normes des documents
    normes_documents = np.linalg.norm(documents_embeddings,axis=1,keepdims=True)
    # Norme de la requête
    normes_requete = np.linalg.norm(query_embeddings)
    #normalisation
    normalisation_documents = documents_embeddings/normes_documents
    normalisation_requete = query_embeddings/normes_requete
    doc.append(normes_documents)

    # Similarités cosinus
    scal = np.dot(normalisation_documents,normalisation_requete)
    return scal

def distance_euclie(vect_A,vect_B):
    dist = 0
    for i in range(len(vect_A)):
        dist += (vect_A[i]-vect_B[i])**2
    return np.sqrt(dist)


def sim(query_embeddings,doc_embedding):
    som = 0
    val_a = 0
    val_b = 0
    for j in range(documents_embeddings.shape[1]):
        som += query_embeddings[j]*doc_embedding[j]
        val_a += query_embeddings[j]**2
        val_b += doc_embedding[j]**2
    deno = np.sqrt(val_a)*np.sqrt(val_b)
    return som/deno


def similarite_cosinus(query_embeddings,documents_embeddings):
    doc = []
    for i in range(len(documents)):
        similarite = sim(query_embeddings,documents_embeddings[i])
        dist_eucli = distance_euclie(query_embeddings,documents_embeddings[i])
        doc.append((similarite,i,dist_eucli))

    doc.sort(key=lambda x: x[0], reverse=True)
    print(doc)
    return doc

def retrieval(query,k):
    query_embeddings = model.encode(query)
    doc = similarite_cosinus(query_embeddings,documents_embeddings)
    for g in range(k):
        position = doc[g][1]

        print(documents[position],doc[g][0],doc[g][2])

retrieval(query,3)
scores = sim_vectorisee(query_embeddings, documents_embeddings)
print(scores)
print(scores.shape)