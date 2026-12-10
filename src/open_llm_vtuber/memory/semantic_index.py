"""Guard empty or incompatible local embedding indexes before multiplication."""

from loguru import logger


def semantic_index_ready(embeddings, candidate_count):
    if (
        embeddings is None
        or candidate_count == 0
        or getattr(embeddings, "ndim", 0) != 2
        or embeddings.shape[0] != candidate_count
        or embeddings.shape[1] == 0
    ):
        logger.info("记忆检索：索引为空或向量矩阵维度不匹配，返回空结果")
        return False
    return True


def semantic_scores(embeddings, query_embedding):
    import numpy as np

    query = np.asarray(query_embedding, dtype=np.float32)
    if query.ndim != 1 or embeddings.shape[1] != query.shape[0]:
        logger.info("记忆检索：查询与索引的向量维度不匹配，返回空结果")
        return None
    return embeddings @ query
