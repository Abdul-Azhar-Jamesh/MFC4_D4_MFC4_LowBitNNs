function out = classify_mnist_int8(img) %#codegen
    persistent net;
    if isempty(net)
        % Load the quantized network we saved earlier
        net = coder.loadDeepLearningNetwork('mnist_qnet.mat');
    end
    % The Pi expects a single image as input
    out = predict(net, img);
end