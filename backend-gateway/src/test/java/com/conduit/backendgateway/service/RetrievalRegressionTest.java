package com.conduit.backendgateway.service;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyInt;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.conduit.backendgateway.domain.rag.KbType;
import com.conduit.backendgateway.domain.rag.RagConfig;
import com.conduit.backendgateway.rag.AiServiceClient;
import com.conduit.backendgateway.rag.AttachmentChunk;
import com.conduit.backendgateway.rag.GraphQueryResult;
import com.conduit.backendgateway.rag.PipelineState;
import com.conduit.backendgateway.rag.RetrievalSource;
import com.conduit.backendgateway.rag.RetrievalUnavailableException;
import com.conduit.backendgateway.rag.RrfFusion;
import com.conduit.backendgateway.repository.KnowledgeBaseRepository.RetrievedChunk;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Test;

/** Ba loi truy hoi (29/12): dinh danh doan, loi bi coi la rong, mat thu hang BM25 khi co file dinh kem. */
class RetrievalRegressionTest {

    private static final UUID AGENT = UUID.randomUUID();
    private static final UUID DOC_A = UUID.randomUUID();
    private static final UUID DOC_B = UUID.randomUUID();

    private final KnowledgeRetrievalService vector = mock(KnowledgeRetrievalService.class);
    private final GraphRetrievalService graph = mock(GraphRetrievalService.class);
    private final AiServiceClient ai = mock(AiServiceClient.class);
    private final RagPipeline pipeline = new RagPipeline(vector, graph, ai);

    private static RetrievedChunk chunk(UUID doc, String text, String file, int index, double distance) {
        return new GraphQueryResult.Chunk(text, file, index, distance, doc);
    }

    private static RagConfig config(KbType kb, Map<String, Object> retrieve) {
        return new RagConfig(kb, null, 5, List.of(new RagConfig.PipelineStep("retrieve", true, retrieve)));
    }

    private static RetrievalSource source(RuntimeException failure, List<RetrievedChunk> chunks) {
        return new RetrievalSource() {
            @Override
            public List<RetrievedChunk> retrieve(PipelineState state, int limit) {
                if (failure != null) {
                    throw failure;
                }
                return chunks;
            }

            @Override
            public boolean hasContent(PipelineState state) {
                return true;
            }
        };
    }

    private static RetrievalUnavailableException down() {
        return new RetrievalUnavailableException("down", null);
    }

    // ---- dinh danh doan ----------------------------------------------------------------------------------------

    @Test
    void twoUploadsWithTheSameFileNameIndexAndTextStayTwoChunks() {
        var a = chunk(DOC_A, "Dieu 1", "luat.txt", 0, 0.1);
        var b = chunk(DOC_B, "Dieu 1", "luat.txt", 0, 0.2);

        assertThat(RrfFusion.fuseKeepingDistance(List.of(a, b), List.of(b), 5))
                .extracting(RetrievedChunk::getKnowledgeBaseId).containsExactly(DOC_B, DOC_A);
        assertThat(RrfFusion.fuse(List.of(a), List.of(b), 5))
                .extracting(RetrievedChunk::getKnowledgeBaseId).containsExactly(DOC_A, DOC_B);
        assertThat(PipelineState.key(a)).isNotEqualTo(PipelineState.key(b));
    }

    @Test
    void vectorAndGraphMergeTheSameChunkWithOrWithoutAGraphDocumentId() {
        var fromVector = chunk(DOC_A, "Dieu 1", "luat.txt", 0, 0.1);
        for (UUID graphDoc : new UUID[] {DOC_A, null}) {
            var fused = RrfFusion.fuse(List.of(fromVector), List.of(chunk(graphDoc, "Dieu 1", "luat.txt", 0, 0.5)), 5);
            assertThat(fused).hasSize(1);
            assertThat(fused.getFirst().getKnowledgeBaseId()).isEqualTo(DOC_A);
        }
    }

    @Test
    void aGraphHitWithoutADocumentIdStillBypassesTheCosineGate() {
        when(vector.retrieve(AGENT, "x", RagPipeline.HYBRID_DEPTH))
                .thenReturn(List.of(chunk(DOC_A, "Dieu 1", "luat.txt", 0, 0.9)));
        when(graph.retrieve(AGENT, "x", RagPipeline.HYBRID_DEPTH))
                .thenReturn(List.of(chunk(null, "Dieu 1", "luat.txt", 0, 0.5)));
        var cfg = new RagConfig(KbType.hybrid, null, 5, List.of(
                new RagConfig.PipelineStep("retrieve", true),
                new RagConfig.PipelineStep("filter_relevance", true, Map.of("max_distance", 0.6, "gate_only", false))));

        assertThat(pipeline.run(AGENT, cfg, "x").chunks()).hasSize(1);
    }

    @Test
    void graphQueryResultReadsTheDocumentIdFromTheAiService() throws Exception {
        var result = new ObjectMapper().readValue("{\"chunks\":[{\"chunk_text\":\"t\",\"source_file\":\"a\","
                + "\"chunk_index\":1,\"distance\":0.5,\"knowledge_base_id\":\"" + DOC_A + "\"}]}", GraphQueryResult.class);

        assertThat(result.chunks().getFirst().getKnowledgeBaseId()).isEqualTo(DOC_A);
    }

    // ---- loi khac rong -----------------------------------------------------------------------------------------

    @Test
    void aFailedSearchIsReportedInsteadOfAnsweringWithoutDocuments() {
        when(vector.retrieve(AGENT, "x", 5)).thenThrow(down());
        var cfg = config(KbType.vector, Map.of());

        var result = pipeline.run(AGENT, cfg, "x");

        assertThat(result.retrievalFailed()).isTrue();
        assertThat(result.callLlm()).isFalse();
        assertThat(result.referenceContext()).isNull();
        assertThatThrownBy(() -> pipeline.retrieveOnly(AGENT, cfg, "x", null))
                .isInstanceOf(RetrievalUnavailableException.class);
    }

    @Test
    void theOldPathWithoutARagConfigAlsoReportsTheFailure() {
        when(vector.referenceContextFor(AGENT, "x")).thenThrow(down());

        assertThat(pipeline.run(AGENT, null, "x").retrievalFailed()).isTrue();
    }

    @Test
    void anEmptyKnowledgeBaseIsNotAFailure() {
        when(vector.retrieve(AGENT, "x", 5)).thenReturn(List.of());

        var result = pipeline.run(AGENT, config(KbType.vector, Map.of()), "x");

        assertThat(result.retrievalFailed()).isFalse();
        assertThat(result.callLlm()).isTrue();
    }

    @Test
    void hybridUsesTheBranchThatStillWorksButNotAnEmptyOne() {
        var cfg = config(KbType.hybrid, Map.of());
        when(vector.retrieve(AGENT, "x", RagPipeline.HYBRID_DEPTH)).thenThrow(down());
        when(graph.retrieve(AGENT, "x", RagPipeline.HYBRID_DEPTH))
                .thenReturn(List.of(chunk(DOC_A, "t", "a", 0, 0.5)), List.of());

        assertThat(pipeline.run(AGENT, cfg, "x").chunks()).hasSize(1);
        assertThat(pipeline.run(AGENT, cfg, "x").retrievalFailed()).isTrue();
    }

    @Test
    void aFailedAttachmentSourceOnlyBlocksTheAnswerWhenNothingElseWasFound() {
        RagPipeline withFiles = new RagPipeline(vector, graph, ai, List.of(), List.of(source(down(), null)));
        var cfg = config(KbType.vector, Map.of());
        when(vector.retrieve(AGENT, "x", 5)).thenReturn(List.of(chunk(DOC_A, "t", "a", 0, 0.1)), List.of());

        assertThat(withFiles.run(AGENT, cfg, "x").retrievalFailed()).isFalse();
        assertThat(withFiles.run(AGENT, cfg, "x").retrievalFailed()).isTrue();
    }

    // ---- thu hang va ngan sach ---------------------------------------------------------------------------------

    @Test
    void attachmentsDoNotResortTheAgentBm25Ranking() {
        var exactWords = chunk(DOC_A, "khop tu khoa", "a", 0, 0.5);
        var semantic = chunk(DOC_A, "gan nghia", "a", 1, 0.2);
        var file = new AttachmentChunk("cua nguoi mua", "f.txt", 0, 0.3);
        RagPipeline withFiles = new RagPipeline(vector, graph, ai, List.of(),
                List.of(source(null, List.of(file))));
        when(vector.retrieveHybrid(AGENT, "x", RagPipeline.BM25_DEPTH, false)).thenReturn(
                new KnowledgeRetrievalService.HybridCandidates(List.of(semantic, exactWords), List.of(exactWords)));

        assertThat(withFiles.run(AGENT, config(KbType.vector, Map.of("bm25", true)), "x").chunks())
                .extracting(RetrievedChunk::getChunkText)
                .containsExactly("khop tu khoa", "cua nguoi mua", "gan nghia");
    }

    @Test
    void moreThanTwentyChunksNeedsAnExplicitMaxChunks() {
        List<RetrievedChunk> many = IntStream.range(0, 40)
                .mapToObj(i -> chunk(DOC_A, "x".repeat(200), "a", i, 0.1)).toList();
        when(vector.retrieve(AGENT, "x", 20)).thenReturn(many.subList(0, 20));
        when(vector.retrieve(AGENT, "x", 40)).thenReturn(many);

        assertThat(pipeline.run(AGENT, config(KbType.vector, Map.of("context_chars", 10000)), "x").chunks()).hasSize(20);
        assertThat(pipeline.run(AGENT, config(KbType.vector, Map.of("context_chars", 10000, "max_chunks", 40)), "x")
                .chunks()).hasSize(40);
    }

    @Test
    void graphNeverAsksTheAiServiceForMoreThanTwenty() {
        when(graph.retrieve(any(), anyString(), anyInt())).thenReturn(List.of());

        pipeline.run(AGENT, config(KbType.graph, Map.of("context_chars", 10000, "max_chunks", 40)), "x");

        org.mockito.Mockito.verify(graph).retrieve(AGENT, "x", 20);
    }
}
