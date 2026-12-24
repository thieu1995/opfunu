function generate_cec2026_gnbg_reference(reference, output)
    % Generate fixtures with the unmodified official GNBG-III fitness.m.
    addpath(reference);
    benchmark_dir = fullfile(reference,'GNBG_III_Benchmarks');
    file = fopen(output,'w');
    cleanup = onCleanup(@() fclose(file));
    fprintf(file,'[\n');
    for pid = 1:24
        data_file = dir(fullfile(benchmark_dir,sprintf('F%d_*.mat',pid)));
        assert(numel(data_file) == 1);
        data = load(fullfile(benchmark_dir,data_file.name),'GNBG');
        p = data.GNBG;
        ndim = p.Dimension;
        optimum = p.OptimumPosition(:)';
        centers = p.Component_MinimumPosition;
        axis = 0:ndim-1;
        signs = (-1).^axis;
        candidates = [zeros(1,ndim); p.MinCoordinate+zeros(1,ndim); p.MaxCoordinate+zeros(1,ndim); ...
            linspace(-95,78,ndim); 85*signs; -96+3*mod(13*axis+axis.^2,63); ...
            optimum+signs/8; optimum+signs/2^22; centers];
        noise_draws = [];
        if p.NoiseLevel > 0
            rng(2026,'twister');
            noise_draws = randn(size(candidates,1),1);
            rng(2026,'twister');
        end
        values = fitness(candidates,p);
        assert(all(isfinite(values)));
        trace = [];
        if p.DynamicPeriod > 0
            trace = dynamic_trace(p,candidates(4,:));
        end
        result = struct('problem',pid,'ndim',ndim,'lower',p.MinCoordinate,'upper',p.MaxCoordinate, ...
            'budget',p.MaxEvals,'threshold',p.AcceptanceThreshold,'minimum',p.OptimumValue, ...
            'optimum',optimum,'centers',centers,'is_global',p.ComponentSigma(:)==p.OptimumValue, ...
            'values',values,'noise_std',p.NoiseLevel,'noise_draws',noise_draws, ...
            'dynamic_period',p.DynamicPeriod,'dynamic_shift',p.DynamicShift,'trace',trace);
        suffix = '';
        if pid < 24
            suffix = ',';
        end
        fprintf(file,'  %s%s\n',jsonencode(result),suffix);
    end
    fprintf(file,']\n');
end

function trace = dynamic_trace(p,point)
    rng(242026,'twister');
    trace = struct('completed',{},'draws',{},'values',{},'centers',{},'optimum',{});
    for step = 1:2
        p.FE = step*p.DynamicPeriod;
        state = rng;
        draws = randn(p.o,p.Dimension);
        rng(state);
        [shifted,p] = fitness(point,p);
        [settled,p] = fitness(point,p);
        trace(step) = struct('completed',step*p.DynamicPeriod,'draws',draws,'values',[shifted settled], ...
            'centers',p.Component_MinimumPosition,'optimum',p.OptimumPosition);
    end
end
