function generate_cec2025_reference(reference, output)
    % Evaluate deterministic candidates with the unmodified official fitness.m.
    addpath(reference);
    file = fopen(output,'w');
    cleanup = onCleanup(@() fclose(file));
    fprintf(file,'[\n');
    for pid = 1:24
        data = load(fullfile(reference,sprintf('f%d.mat',pid)),'GNBG');
        p = data.GNBG;
        ndim = p.Dimension;
        optimum = p.OptimumPosition(:)';
        centers = p.Component_MinimumPosition;
        axis = 0:ndim-1;
        signs = (-1).^axis;
        candidates = [zeros(1,ndim); p.MinCoordinate+zeros(1,ndim); p.MaxCoordinate+zeros(1,ndim); ...
            linspace(-95,78,ndim); 85*signs; -96+3*mod(13*axis+axis.^2,63); ...
            optimum+signs/8; optimum+signs/2^22; centers];
        values = fitness(candidates,p);
        assert(all(isfinite(values)));
        result = struct('problem',pid,'ndim',ndim,'lower',p.MinCoordinate,'upper',p.MaxCoordinate, ...
            'budget',p.MaxEvals,'threshold',p.AcceptanceThreshold,'minimum',p.OptimumValue, ...
            'optimum',optimum,'centers',centers,'is_global',p.ComponentSigma(:)==p.OptimumValue,'values',values);
        suffix = '';
        if pid < 24
            suffix = ',';
        end
        fprintf(file,'  %s%s\n',jsonencode(result),suffix);
    end
    fprintf(file,']\n');
end
