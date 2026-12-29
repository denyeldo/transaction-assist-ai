import hashlib
import json

from sqlalchemy import (
    select,
    exists,
    text,
    update,
    func,
    literal_column,
)

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import aliased

from app.database.session import SessionLocal

from app.models.knowledge_chunk import (
    KnowledgeChunkEntity,
)

from app.models.knowledge_document import (
    KnowledgeDocumentEntity,
)

from app.rag.hybrid_ranker import (
    RankedCandidate,
    fuse_rankings,
    keyword_query,
    rerank_candidates,
)

from app.schemas.knowledge import (
    KnowledgeSearchRequest,
    KnowledgeSearchResult,
    KnowledgeDocument,
)


class MetadataKnowledgeRepository:

    def register(self, **values):

        stmt = (
            insert(KnowledgeDocumentEntity)
            .values(**values)
            .on_conflict_do_nothing(
                index_elements=[
                    "tenant_id",
                    "document_id",
                    "version",
                ]
            )
            .returning(
                KnowledgeDocumentEntity.id
            )
        )

        with SessionLocal() as session, session.begin():

            return session.execute(
                stmt
            ).scalar_one_or_none()

    def complete(
        self,
        registry_id,
        chunks,
        vectors,
    ):

        with SessionLocal() as session, session.begin():

            row = session.get(
                KnowledgeDocumentEntity,
                registry_id,
                with_for_update=True,
            )

            if (
                row is None
                or row.status != "PROCESSING"
            ):

                raise RuntimeError(
                    "Document is not in PROCESSING state"
                )

            session.add_all(
                KnowledgeChunkEntity(
                    knowledge_document_id=registry_id,
                    chunk_index=chunk.metadata[
                        "chunk_index"
                    ],
                    content=chunk.page_content,
                    chunk_metadata=chunk.metadata,
                    embedding=vector,
                )

                for chunk, vector in zip(
                    chunks,
                    vectors,
                    strict=True,
                )
            )

            row.status = "COMPLETED"
            row.chunk_count = len(chunks)

            session.flush()
            session.refresh(row)

            result = KnowledgeDocument.model_validate(
                row
            )

        return result

    def fail(
        self,
        registry_id,
    ):

        entity = KnowledgeDocumentEntity

        with SessionLocal() as session, session.begin():

            session.execute(
                update(entity)
                .where(
                    entity.id == registry_id,
                    entity.status == "PROCESSING",
                )
                .values(
                    status="FAILED",
                    error_message=(
                        "Document ingestion failed"
                    ),
                )
            )

    # -------------------------------------------------
    # Lesson 8.13 - Document revision fingerprint
    # -------------------------------------------------

    def get_document_revision(
        self,
        tenant_id: str,
    ) -> str:

        doc = KnowledgeDocumentEntity

        stmt = (
            select(
                doc.id,
                doc.document_id,
                doc.version,
                doc.source,
                doc.file_type,
                doc.checksum,
                doc.embedding_provider,
                doc.embedding_model,
                doc.embedding_dimensions,
                doc.chunk_count,
                doc.updated_at,
            )
            .where(
                doc.tenant_id == tenant_id,
                doc.status == "COMPLETED",
            )
            .order_by(
                doc.id.asc()
            )
        )

        with SessionLocal() as session:

            rows = session.execute(
                stmt
            ).all()

        revision_data = {
            "tenant_id": tenant_id,
            "documents": [
                list(row)
                for row in rows
            ],
        }

        serialized = json.dumps(
            revision_data,
            default=str,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    # -------------------------------------------------
    # Vector, keyword and hybrid search
    # -------------------------------------------------

    def search(
        self,
        request: KnowledgeSearchRequest,
        vector,
        provider,
        model,
        *,
        return_candidates: bool = False,
    ):

        if return_candidates and (
            request.search_mode != "hybrid"
            or request.rerank
        ):

            raise ValueError(
                "Candidate retrieval requires "
                "unreranked hybrid"
            )

        doc = KnowledgeDocumentEntity
        chunk = KnowledgeChunkEntity

        newer = aliased(doc)

        distance = chunk.embedding.cosine_distance(
            vector
        )

        stmt = (
            select(
                chunk.id.label("chunk_id"),
                doc.document_id,
                doc.version,
                doc.source,
                chunk.chunk_index,
                chunk.content,
                chunk.chunk_metadata,
                distance.label("distance"),
            )
            .join(
                doc,
                chunk.knowledge_document_id == doc.id,
            )
            .where(
                doc.tenant_id == request.tenant_id,
                doc.status == "COMPLETED",
                doc.embedding_provider == provider,
                doc.embedding_model == model,
                doc.embedding_dimensions == len(vector),

                distance <= (
                    1 - request.min_similarity
                ),

                chunk.chunk_metadata[
                    "metadata_revision"
                ].as_integer() == 1,

                chunk.chunk_metadata[
                    "identity_validated"
                ].as_boolean().is_(True),
            )
        )

        # Document ID filtering.

        if request.document_id is not None:

            stmt = stmt.where(
                doc.document_id == request.document_id
            )

        # Document version filtering.

        if request.version is not None:

            stmt = stmt.where(
                doc.version == request.version
            )

        else:

            # Retrieve the latest completed version
            # unless an explicit version was requested.

            stmt = stmt.where(
                ~exists(
                    select(1)
                    .select_from(newer)
                    .where(
                        newer.tenant_id == doc.tenant_id,
                        newer.document_id == doc.document_id,
                        newer.status == "COMPLETED",
                        newer.version > doc.version,
                    )
                )
            )

        # Error code metadata filtering.

        if request.error_code is not None:

            stmt = stmt.where(
                chunk.chunk_metadata[
                    "error_code"
                ].astext == request.error_code
            )

        vector_rows = []
        keyword_rows = []

        with SessionLocal() as session, session.begin():

            # Hybrid search needs one consistent
            # database snapshot for both search branches.

            if request.search_mode == "hybrid":

                session.execute(
                    text(
                        "SET TRANSACTION "
                        "ISOLATION LEVEL REPEATABLE READ"
                    )
                )

            # Preserve the exact vector search
            # behaviour from the earlier lessons.

            session.execute(
                text(
                    "SET LOCAL enable_indexscan = off"
                )
            )

            # -----------------------------------------
            # Vector search
            # -----------------------------------------

            if request.search_mode in (
                "vector",
                "hybrid",
            ):

                limit = (
                    request.top_k

                    if request.search_mode == "vector"

                    else request.candidate_k
                )

                vector_stmt = (
                    stmt
                    .order_by(
                        distance,
                        chunk.id,
                    )
                    .limit(limit)
                )

                vector_rows = (
                    session.execute(vector_stmt)
                    .mappings()
                    .all()
                )

            # -----------------------------------------
            # Keyword search
            # -----------------------------------------

            if request.search_mode in (
                "keyword",
                "hybrid",
            ):

                query = keyword_query(
                    request.query
                )

                if query:

                    config = literal_column(
                        "'english'::regconfig"
                    )

                    document_vector = func.to_tsvector(
                        config,
                        chunk.content,
                    )

                    ts_query = func.websearch_to_tsquery(
                        config,
                        query,
                    )

                    keyword_score = func.ts_rank_cd(
                        document_vector,
                        ts_query,
                    )

                    keyword_stmt = (
                        stmt
                        .add_columns(
                            keyword_score.label(
                                "keyword_score"
                            )
                        )
                        .where(
                            document_vector.bool_op(
                                "@@"
                            )(ts_query)
                        )
                        .order_by(
                            keyword_score.desc(),
                            chunk.id,
                        )
                        .limit(
                            request.candidate_k
                        )
                    )

                    keyword_rows = (
                        session.execute(keyword_stmt)
                        .mappings()
                        .all()
                    )

        # Merge retrieved rows using chunk ID.

        rows = {
            row["chunk_id"]: row
            for row in [
                *vector_rows,
                *keyword_rows,
            ]
        }

        keyword_scores = {
            row["chunk_id"]: float(
                row["keyword_score"]
            )
            for row in keyword_rows
        }

        # ---------------------------------------------
        # Ranking
        # ---------------------------------------------

        if request.search_mode == "vector":

            ranked = [
                RankedCandidate(
                    row["chunk_id"],
                    self.similarity(row),
                    vector_rank=rank,
                )

                for rank, row in enumerate(
                    vector_rows,
                    1,
                )
            ]

        elif request.search_mode == "keyword":

            ranked = [
                RankedCandidate(
                    row["chunk_id"],
                    keyword_scores[row["chunk_id"]],
                    keyword_rank=rank,
                )

                for rank, row in enumerate(
                    keyword_rows,
                    1,
                )
            ]

        else:

            # Reciprocal Rank Fusion.

            ranked = fuse_rankings(
                [
                    row["chunk_id"]
                    for row in vector_rows
                ],
                [
                    row["chunk_id"]
                    for row in keyword_rows
                ],
            )

            # Existing heuristic reranking.

            if request.rerank:

                ranked = rerank_candidates(
                    ranked,
                    request.query,
                    {
                        key: row["content"]
                        for key, row in rows.items()
                    },
                )

        # ---------------------------------------------
        # Map results to response schema
        # ---------------------------------------------

        results = []

        selected = (
            ranked

            if return_candidates

            else ranked[:request.top_k]
        )

        for candidate in selected:

            row = rows[
                candidate.chunk_id
            ]

            results.append(
                KnowledgeSearchResult(
                    chunk_id=row["chunk_id"],
                    document_id=row["document_id"],
                    version=row["version"],
                    source=row["source"],
                    chunk_index=row["chunk_index"],
                    content=row["content"],
                    chunk_metadata=row["chunk_metadata"],

                    similarity=self.similarity(
                        row
                    ),

                    ranking_score=(
                        candidate.ranking_score
                    ),

                    vector_rank=(
                        candidate.vector_rank
                    ),

                    keyword_rank=(
                        candidate.keyword_rank
                    ),

                    keyword_score=keyword_scores.get(
                        candidate.chunk_id
                    ),

                    rerank_score=(
                        candidate.rerank_score
                    ),
                )
            )

        return results

    @staticmethod
    def similarity(row):

        return max(
            -1.0,
            min(
                1.0,
                1 - float(row["distance"]),
            ),
        )