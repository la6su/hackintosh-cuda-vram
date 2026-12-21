// Qwen3 ChatML frontend for a local GGUF. The Qwen4 pack uses different token IDs.
struct MacFrontend {
    const llama_vocab *vocab{};
    uint32_t limit{};
    static void invalid(const char* msg){throw RequestError(RequestErrorKind::InvalidRequest,msg);}
    std::vector<TokenId> encode(std::string_view s,bool special) const {
        if(s.size()>8*1024*1024) invalid("Text too long");
        std::vector<TokenId> ids(s.size()+8);
        int n=llama_tokenize(vocab,s.data(),int(s.size()),ids.data(),int(ids.size()),false,special);
        if(n<0) invalid("Tokenization failed");
        ids.resize(n);
        return ids;
    }
    std::vector<TokenId> tokenize_text(std::string_view s)const {return encode(s,false);}
    text::PreparedText prepare_tokens(std::vector<TokenId> ids,bool)const {
        if(ids.empty()) invalid("Empty prompt");
        if(ids.size()>=limit) throw RequestError(RequestErrorKind::ContextLengthExceeded,"Prompt too long");
        for(auto id:ids) if(id<0 || id>=llama_vocab_n_tokens(vocab)) invalid("Token outside vocabulary");
        text::PreparedText out;out.token_ids=std::move(ids);return out;
    }
    text::PreparedText prepare(PromptInput input,const PreparationControl& control)const{
        auto t=Clock::now();
        if(input.options.enable_thinking.value_or(false) || !input.options.tool_jsons.empty())
            invalid("This build supports text chat without tools or thinking");
        std::vector<TokenId> ids;
        auto add=[&](std::string_view s,bool special=false){
            auto v=encode(s,special);ids.insert(ids.end(),v.begin(),v.end());
        };
        for(auto& m:input.messages){
            if(control.cancellation.requested()) throw RequestError(RequestErrorKind::Cancelled,"Cancelled");
            if(m.role==ChatRole::Tool || !m.tool_calls.empty()) invalid("Tools are disabled");
            const char* role=m.role==ChatRole::User?"user":m.role==ChatRole::Assistant?"assistant":"system";
            add(std::string("<|im_start|>")+role+"\n",true);
            if(m.parts.empty()) add(m.content);
            for(auto& part:m.parts){
                if(part.kind!=MessagePart::Kind::Text) invalid("Only text is supported");
                add(part.text);
            }
            add("<|im_end|>\n",true);
        }
        add("<|im_start|>assistant\n<think>\n\n</think>\n\n",true);
        auto p=prepare_tokens(std::move(ids),false);
        p.stats.seconds=p.stats.tokenize_seconds=seconds_between(t,Clock::now());
        return p;
    }
    uint32_t count_tokens(PromptInput in,const PreparationControl& c)const{
        return prepare(std::move(in),c).token_ids.size();
    }
    ModelSamplingDefaults sampling_defaults()const{return {};}
    ResolvedSamplingParameters resolve_sampling(const SamplingOverrides& s,bool,uint64_t seed)const{
        ResolvedSamplingParameters r;r.seed=s.seed.value_or(seed);
        if(s.frequency_penalty.value_or(0)!=0 || s.presence_penalty.value_or(0)!=0)
            invalid("Only exact greedy decoding is enabled");
        return r;
    }
};
struct MacRuntime {
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model{nullptr,llama_model_free};
    std::unique_ptr<llama_context,decltype(&llama_free)> ctx{nullptr,llama_free};
    std::unique_ptr<QweGpu> gpu;
};
