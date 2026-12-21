void Engine::Impl::start_runtime() {
    auto t=Clock::now();
    if(options.max_context<512 || options.max_context>16384) throw StartupError("ctx outside [512,16384]");
    ggml_backend_load_all_from_path(std::getenv("QWE_GGML_BIN"));
    llama_backend_init();
    ggml_backend_dev_t devs[]={ggml_backend_dev_by_name("CUDA0"),nullptr};
    if(!devs[0]) throw StartupError("CUDA0 not found");
    rt_=std::make_unique<MacRuntime>();
    rt_->gpu=std::make_unique<QweGpu>();
    memory.device_total_bytes=rt_->gpu->dev.total_vram();
    size_t total=0;
    DRIVER_CHECK(cuMemGetInfo(&memory.device_free_at_start,&total));
    auto mp=llama_model_default_params();mp.devices=devs;mp.n_gpu_layers=99;
    rt_->model.reset(llama_model_load_from_file(options.model_dir.c_str(),mp));
    if(!rt_->model) throw StartupError("Unable to load GGUF");
    size_t free1=0,free2=0;
    DRIVER_CHECK(cuMemGetInfo(&free1,&total));
    if(free1>=memory.device_free_at_start || memory.device_free_at_start-free1<8ULL*1024*1024*1024)
        throw StartupError("14B VRAM allocation not confirmed");
    memory.dense_weight_bytes=memory.device_free_at_start-free1;
    auto cp=llama_context_default_params();
    cp.n_ctx=options.max_context;cp.n_batch=64;cp.n_ubatch=64;
    cp.n_threads=cp.n_threads_batch=8;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k=cp.type_v=GGML_TYPE_BF16;
    rt_->ctx.reset(llama_init_from_model(rt_->model.get(),cp));
    if(!rt_->ctx) throw StartupError("Failed to create context");
    DRIVER_CHECK(cuMemGetInfo(&free2,&total));
    memory.state_bytes=free1>free2?free1-free2:0;
    memory.max_context=options.max_context;
    memory.kv_cache=KvCacheStorage::BF16;
    frontend.vocab=llama_model_get_vocab(rt_->model.get());frontend.limit=options.max_context;
    load.model_dir=options.model_dir;load.model_name="Qwen3-14B Q6_K / Qwengine Mac hybrid";
    load.architecture="Qwen3 GGUF + Qwengine CUDA argmax";
    load.load_seconds=seconds_between(t,Clock::now());
    available=true;
}
void Engine::Impl::publish_stats(){}
void Engine::Impl::process(RequestState& rq){
    auto start=Clock::now();
    if(start>rq.deadline) throw RequestError(RequestErrorKind::QueueTimeout,"Timed out waiting");
    auto ctx=rt_->ctx.get();
    auto& ids=rq.prompt.token_ids;
    const auto* vocab=frontend.vocab;
    llama_memory_clear(llama_get_memory(ctx),true);
    GenerationResult result;
    result.prompt=rq.summary;
    result.timings.prepare_seconds=rq.preparation.seconds;
    if(rq.streaming()){
        Event event; event.kind=Event::Kind::Start; event.start={rq.summary,0};rq.push(std::move(event));
    }
    auto decode=[&](llama_token* tokens,int count) {
        auto batch=llama_batch_get_one(tokens,count);
        if(llama_decode(ctx,batch)!=0) throw std::runtime_error("GGUF decode failed");
    };
    for(size_t i=0;i<ids.size();i+=64){
        if(rq.cancelled.load()) throw RequestError(RequestErrorKind::Cancelled,"Cancelled");
        decode(ids.data()+i,int(std::min<size_t>(64,ids.size()-i)));
        if(rq.streaming() && rq.observation.prompt_progress) {
            Event e;e.kind=Event::Kind::Progress;
            e.progress={rq.summary.prompt_tokens,0,uint32_t(std::min(i+64,ids.size())),ns_between(start,Clock::now())};
            rq.push(std::move(e));
        }
    }
    auto pref=Clock::now();
    result.timings.prefill_seconds=result.timings.prompt_wall_seconds=seconds_between(start,pref);
    auto limit=std::min<size_t>(rq.options.execution.requested_output_tokens,options.max_context-ids.size());
    result.finish_reason=limit<rq.options.execution.requested_output_tokens?FinishReason::ContextCapacity:FinishReason::OutputLimit;
    std::string pending;
    auto publish=[&](size_t n){
        if(!n)return;
        // Hold partial UTF-8 bytes between tokens, including arbitrary stop-string boundaries.
        auto bytes=reinterpret_cast<const unsigned char*>(pending.data());
        size_t k=0;
        while(k<n) {
            int size=bytes[k]<128?1:(bytes[k]&0xe0)==0xc0?2:(bytes[k]&0xf0)==0xe0?3:(bytes[k]&0xf8)==0xf0?4:0;
            if(!size)throw std::runtime_error("Invalid token encoding");
            if(k+size>n)break;
            k+=size;
        }
        if(!k)return;
        auto part=pending.substr(0,k);pending.erase(0,k);result.content+=part;
        if(rq.streaming()) { Event e;e.kind=Event::Kind::Delta;e.delta={OutputChannel::Content,std::move(part)};rq.push(std::move(e)); }
    };
    for(size_t i=0;i<limit;++i){
        if(rq.cancelled.load()){result.finish_reason=FinishReason::Cancelled;break;}
        auto* logits=llama_get_logits_ith(ctx,-1);
        int n=llama_vocab_n_tokens(vocab);
        llama_token id=rt_->gpu->argmax(logits,n);
        if(std::getenv("QWE_VERIFY_ARGMAX") && id!=std::max_element(logits,logits+n)-logits)
            throw std::runtime_error("GPU/CPU argmax mismatch");
        if(!i)result.timings.first_token_seconds=seconds_between(start,Clock::now());
        result.generated_token_ids.push_back(id);
        const auto& stops=rq.options.stop;
        if(llama_vocab_is_eog(vocab,id) || std::find(stops.token_ids.begin(),stops.token_ids.end(),id)!=stops.token_ids.end()){
            result.finish_reason=FinishReason::StopToken;break;
        }
        char buf[8192];int m=llama_token_to_piece(vocab,id,buf,sizeof(buf),0,false);
        if(m<0)throw std::runtime_error("Token too large");
        pending.append(buf,m);
        size_t hold=0,found=std::string::npos;
        for(auto& stop:stops.strings){
            if(stop.text.empty())continue;
            size_t pos=pending.find(stop.text);
            if(pos<found){found=pos;result.matched_stop_string=stop.text;}
            hold=std::max(hold,stop.text.size()-1);
        }
        if(found!=std::string::npos){publish(found);pending.clear();result.finish_reason=FinishReason::StopString;break;}
        publish(pending.size()>hold?pending.size()-hold:0);
        if(i+1<limit)decode(&id,1);
    }
    publish(pending.size());
    auto end=Clock::now();
    result.timings.generation_wall_seconds=result.timings.decode_seconds=seconds_between(pref,end);
    result.timings.total_seconds=seconds_between(start,end)+rq.preparation.seconds;
    {
        std::lock_guard lock(mu);
        ++stats.requests;stats.computed_prefill_tokens+=ids.size();
        stats.committed_decode_tokens+=result.generated_token_ids.size();
        stats.decode_steps+=result.generated_token_ids.size();
        stats.prefill_seconds+=result.timings.prefill_seconds;
        stats.decode_seconds+=result.timings.decode_seconds;
    }
    std::fprintf(stderr,"Qwengine argmax launched %zu times, prompt=%zu, post-prefill=%.4f s, verify=%d\n",
                 result.generated_token_ids.size(),ids.size(),result.timings.decode_seconds,std::getenv("QWE_VERIFY_ARGMAX")!=nullptr);
    rq.finish(std::move(result));
}
