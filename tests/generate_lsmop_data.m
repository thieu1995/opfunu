function generate_lsmop_data(original_dir, platemo_dir, output)
    % Generate fixtures with the unmodified evaluators distributed by the authors.
    problems = fullfile(platemo_dir,'Problems');
    addpath(original_dir,problems, ...
        fullfile(problems,'Multi-objective optimization','LSMOP'), ...
        fullfile(platemo_dir,'Algorithms','Utility functions'));
    cases = struct('name', {}, 'variant', {}, 'n_obj', {}, 'ndim', {}, 'nk', {}, 'F', {}, 'PF', {});
    platemo_configs = [2,200,5; 3,300,5; 6,611,3; 10,1000,5];
    for id = 1:9
        name = sprintf('LSMOP%d',id);
        for m = [2 3 6 10]
            [~,bounds] = LSMOP('init',name,m,1);
            X = candidates(bounds(1,:));
            F = LSMOP('fitness',name,m,X);
            PF = [];
            if m == 2
                PF = LSMOP('PF',name,m,33);
            end
            cases(end+1) = record(name,'original',m,size(X,2),5,F,PF);
        end
        for config = platemo_configs'
            m = config(1); d = config(2); nk = config(3);
            problem = feval(name,'M',m,'D',d,'parameter',{nk});
            F = problem.CalObj(candidates(problem.upper));
            PF = [];
            if m == 2 && id == 9
                PF = problem.GetOptimum(33);
            end
            cases(end+1) = record(name,'platemo',m,d,nk,F,PF);
        end
    end
    file = fopen(output,'w');
    cleanup = onCleanup(@() fclose(file));
    fprintf(file,'%s\n',jsonencode(cases));
end

function X = candidates(upper)
    rows = (1:6)';
    columns = 1:numel(upper);
    fractions = mod(rows .* (13 * columns + 19) + columns.^2 + 11 * rows.^2,63) / 64;
    fractions(1:3,:) = repmat([0; 1; 0.5],1,numel(upper));
    X = fractions .* upper;
end

function value = record(name, variant, m, d, nk, F, PF)
    assert(all(isfinite(F),'all'));
    assert(all(isfinite(PF),'all'));
    value = struct('name',name,'variant',variant,'n_obj',m,'ndim',d,'nk',nk,'F',F,'PF',PF);
end
