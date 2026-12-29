package com.conduit.backendgateway.service;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyMap;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.multipart;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.put;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import com.conduit.backendgateway.domain.User;
import com.conduit.backendgateway.domain.enums.UserRole;
import com.conduit.backendgateway.domain.rag.RagMode;
import com.conduit.backendgateway.rag.AiServiceClient;
import com.conduit.backendgateway.rag.ChunkEmbeddingResult;
import com.conduit.backendgateway.rag.QueryEmbedding;
import com.conduit.backendgateway.repository.AgentRepository;
import com.conduit.backendgateway.repository.UserRepository;
import com.conduit.backendgateway.security.JwtService;
import com.conduit.backendgateway.storage.ObjectStorage;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.http.MediaType;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.mock.web.MockMultipartFile;
import org.springframework.test.context.bean.override.mockito.MockitoBean;
import org.springframework.test.web.servlet.MockMvc;

/**
 * P0.4a qua HTTP va pgvector that (ai-service va S3 gia, khong ton phi): agent moi, KHONG mo form cau hinh, tai file
 * len la nap dung cau hinh Automatic; Custom cung cau hinh cho cung doan; agent cu giu cach nap cu.
 */
@SpringBootTest
@AutoConfigureMockMvc
class AutomaticRagFlowTest {

    private static final Map<String, Object> R1_PARAMS = Map.of("size", 500, "overlap", 0, "min_size", 200);

    @Autowired private MockMvc mockMvc;
    @Autowired private JwtService jwtService;
    @Autowired private UserRepository userRepository;
    @Autowired private AgentRepository agentRepository;
    @Autowired private RagPipeline ragPipeline;
    @Autowired private JdbcTemplate jdbc;
    @Autowired private ObjectMapper json;
    @MockitoBean private AiServiceClient ai;
    @MockitoBean private ObjectStorage storage;

    private User creator;
    private String token;

    @BeforeEach
    void setUp() {
        creator = new User();
        creator.setEmail("auto-" + UUID.randomUUID() + "@conduit.dev");
        creator.setPasswordHash("x");
        creator.setFullName("Auto");
        creator.setRole(UserRole.creator);
        creator = userRepository.saveAndFlush(creator);
        token = "Bearer " + jwtService.generateAccessToken(creator);
        when(storage.put(anyString(), any(), anyString())).thenReturn("s3://test/file");
        ChunkEmbeddingResult chunks = new ChunkEmbeddingResult("m", 1, List.of(
                new ChunkEmbeddingResult.Chunk(0, "gio mo cua 9h", axis(1)),
                new ChunkEmbeddingResult.Chunk(1, "dia chi o Thu Duc", axis(2))));
        when(ai.chunkAndEmbed(anyString(), any(), anyString(), anyMap(), eq(false))).thenReturn(chunks);
        when(ai.chunkAndEmbed(anyString(), any())).thenReturn(chunks);
        when(ai.embedQuery(anyString())).thenReturn(new QueryEmbedding("m", 1, axis(1)));
    }

    @AfterEach
    void cleanUp() {
        String mine = "(SELECT id FROM agents WHERE creator_id = ?)";
        jdbc.update("DELETE FROM kb_chunks WHERE agent_id IN " + mine, creator.getId());
        jdbc.update("DELETE FROM knowledge_bases WHERE agent_id IN " + mine, creator.getId());
        jdbc.update("DELETE FROM agents WHERE creator_id = ?", creator.getId());
        jdbc.update("DELETE FROM users WHERE id = ?", creator.getId());
    }

    @Test
    void aNewAgentWorksWithoutOpeningTheConfigAndCustomWithTheSameSettingsRetrievesTheSame() throws Exception {
        UUID auto = createAgent();
        assertThat(agentRepository.findById(auto).orElseThrow().getRagMode()).isEqualTo(RagMode.automatic);
        upload(auto);
        verify(ai).chunkAndEmbed(eq("doc.txt"), any(), eq("structure"), eq(R1_PARAMS), eq(false));
        verify(ai, never()).chunkAndEmbed(anyString(), any());

        UUID custom = createAgent();
        JsonNode config = json.readTree(mockMvc.perform(put("/agents/{id}/rag-config/automatic", auto)
                .header("Authorization", token)).andExpect(status().isOk()).andReturn().getResponse()
                .getContentAsString()).get("rag_config");
        JsonNode saved = json.readTree(mockMvc.perform(put("/agents/{id}/rag-config", custom)
                .header("Authorization", token).contentType(MediaType.APPLICATION_JSON).content(config.toString()))
                .andExpect(status().isOk()).andReturn().getResponse().getContentAsString());
        assertThat(saved.get("mode").asText()).isEqualTo("custom");
        assertThat(saved.get("rag_config")).isEqualTo(config);
        upload(custom);

        JsonNode hits = retrieve(auto);
        assertThat(hits.get("context_chars").asInt()).isEqualTo(5000);
        assertThat(hits.get("hits").get(0).get("text").asText()).isEqualTo("gio mo cua 9h");
        assertThat(retrieve(custom)).isEqualTo(hits);
        // Chat dung dung cac doan ma man hinh thu truy hoi cho thay; khong co luot LLM nao de chon cau hinh.
        var chat = ragPipeline.run(auto, agentRepository.findById(auto).orElseThrow().getRagConfig(), "may gio mo cua?");
        assertThat(chat.chunks()).extracting(c -> c.getChunkText())
                .containsExactlyElementsOf(hits.get("hits").findValuesAsText("text"));
        verify(ai, never()).analyzeQuery(anyString());
    }

    @Test
    void anOldAgentWithoutConfigKeepsItsIngestionAndSwitchingToAutomaticDoesNotReindex() throws Exception {
        UUID old = createAgent();
        jdbc.update("UPDATE agents SET rag_config = NULL, rag_mode = NULL WHERE id = ?", old);
        upload(old);
        verify(ai).chunkAndEmbed(eq("doc.txt"), any());
        assertThat(ragPipeline.run(old, null, "may gio mo cua?").referenceContext()).isNotNull();

        mockMvc.perform(put("/agents/{id}/rag-config/automatic", old).header("Authorization", token))
                .andExpect(status().isOk());
        verify(ai, never()).chunkAndEmbed(anyString(), any(), anyString(), anyMap(), eq(false));
        assertThat(jdbc.queryForObject("SELECT count(*) FROM kb_chunks WHERE agent_id = ?", Long.class, old))
                .isEqualTo(2);
        assertThat(retrieve(old).get("hits")).hasSize(2);
    }

    private UUID createAgent() throws Exception {
        String body = mockMvc.perform(post("/agents").header("Authorization", token)
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"title\":\"A\",\"price_vnd\":0,\"default_credit_granted\":0}"))
                .andExpect(status().is2xxSuccessful()).andReturn().getResponse().getContentAsString();
        return UUID.fromString(json.readTree(body).get("id").asText());
    }

    private void upload(UUID agent) throws Exception {
        mockMvc.perform(multipart("/agents/{id}/knowledge-base", agent)
                        .file(new MockMultipartFile("file", "doc.txt", "text/plain", "x".getBytes()))
                        .header("Authorization", token))
                .andExpect(status().is2xxSuccessful());
        for (int i = 0; i < 100; i++) {
            if (jdbc.queryForObject("SELECT count(*) FROM knowledge_bases WHERE agent_id = ? AND status = 'ready'",
                    Long.class, agent) == 1) {
                return;
            }
            Thread.sleep(50);
        }
        throw new AssertionError("Knowledge base never became ready");
    }

    private JsonNode retrieve(UUID agent) throws Exception {
        return json.readTree(mockMvc.perform(post("/agents/{id}/rag-config/retrieval-test", agent)
                        .header("Authorization", token).contentType(MediaType.APPLICATION_JSON)
                        .content("{\"question\":\"may gio mo cua?\"}"))
                .andExpect(status().isOk()).andReturn().getResponse().getContentAsString());
    }

    private static List<Double> axis(int i) {
        List<Double> v = new ArrayList<>(Collections.nCopies(1536, 0.0));
        v.set(i, 1.0);
        v.set(0, 0.5);
        return v;
    }
}
