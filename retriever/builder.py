from qdrant_client import QdrantClient, models
from FlagEmbedding import BGEM3FlagModel, FlagReranker
from config.settings import settings
import logging

logger = logging.getLogger(__name__)

class RetrieverBuilder:
    def __init__(self):
        
        self.model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)
        self.reranker = FlagReranker('BAAI/bge-reranker-v2-m3', use_fp16=True)
        
        self.collection_name = settings.DB_COLLECTION_NAME
        self.clientDB = QdrantClient(path=settings.DB_PATH)
        
        if not self.clientDB.collection_exists(collection_name = self.collection_name):
            self.clientDB.create_collection(
                collection_name = self.collection_name,
                vectors_config = {
                    "dense": models.VectorParams(
                        size = 1024,  
                        distance = models.Distance.COSINE  
                    )
                },
                sparse_vectors_config = {
                    "sparse": models.SparseVectorParams()
                }
            )

    def _make_vectors(self, doc):
        
        # the model generates both dense and sparse representations simultaneously
        embeddings = self.model.encode([doc], return_dense=True, return_sparse=True)
        
        # dense vector
        dense_vector = embeddings['dense_vecs'][0].tolist()
        
        # sparce dict
        # BGE-M3 format: { 'word_id': weight } to Qdrant format: (indices & values)
        sparse_output = embeddings['lexical_weights'][0]
        sparse_kv = {
            "indices": [int(k) for k in sparse_output.keys()],
            "values": [float(v) for v in sparse_output.values()]
        }
        
        return dense_vector, sparse_kv

    def build_hybrid_retriever(self, documents):
        
        try:
            for idx, doc in enumerate(documents):
                
                metadata = doc.metadata
                content = doc.page_content
                
                dense_vector, sparse_kv = self._make_vectors(content)
            
                self.clientDB.upload_points(
                    collection_name = self.collection_name,
                    points = [
                        models.PointStruct(
                            id = idx,
                            vector = {
                                "dense": dense_vector,
                                "sparse": {
                                    "indices": sparse_kv['indices'],
                                    "values": sparse_kv['values']
                                }
                            },
                            payload = {
                                # "header 1": metadata["Header 1"],
                                # "header 2": metadata["Header 2"],
                                "text": content,
                            }
                        )
                    ]
                )
            logger.info(f"Hybrid retriever created successfully, with {len(documents)} items in the collection")
        
        except Exception as e:
            logger.error(f"Failed to build hybrid retriever: {e}")
            raise
    
    def hybrid_search(self, query_text, top_k=2):
    
        dense_vector, sparse_values = self._make_vectors(query_text)

        results = self.clientDB.query_points(
            collection_name = self.collection_name,
            prefetch = [
                # dense search
                models.Prefetch(
                    query = dense_vector,
                    using = "dense",
                    limit = top_k * 2
                ),
                # sparse search
                models.Prefetch(
                    query = models.SparseVector(**sparse_values),
                    using = "sparse",
                    limit = top_k * 2
                )
            ],
            query = models.FusionQuery(
                fusion = models.Fusion.RRF  # Reciprocal Rank Fusion for combining scores
            ),
            limit = top_k
        )
        
        return results.points

    def hybrid_search_with_rerank(self, query_text, top_k=2, initial_k=10):

        candidates = self.hybrid_search(query_text, top_k=initial_k)
        
        if not candidates:
            return []

        pairs = [[query_text, f'{point.payload["header 1"]} {point.payload["text"]}'] for point in candidates]
        
        scores = self.reranker.compute_score(pairs, normalize=True)
        
        if isinstance(scores, float):
            scores = [scores]

        for point, score in zip(candidates, scores):
            point.score = float(score)
            
        reranked_results = sorted(candidates, key=lambda x: x.score, reverse=True)
        
        return reranked_results[:top_k]