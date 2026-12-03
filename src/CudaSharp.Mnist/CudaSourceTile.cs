namespace CudaSharp.Mnist;

public static partial class Program
{
    public static string CudaSourceTile => TileForwardSource + TileBackwardSource;

    const string TileForwardSource =
        """
        typedef unsigned int uint32_t;

        #include <cuda_tile.h>

        #define FILTER1_SIZE 5
        #define FILTER2_SIZE 3
        #define INPUT_SIZE 28
        #define POOL1_SIZE 12
        #define POOL2_SIZE 5
        #define FC1_INPUTS 400
        #define FC1_OUTPUTS 256
        #define FC2_OUTPUTS 10

        __tile_global__ void clear_gradient(float* __restrict__ d_grad, int num_elements)
        {
            namespace ct = cuda::tiles;
            using IntTile = ct::tile<int, ct::shape<256>>;
            using FloatTile = ct::tile<float, ct::shape<256>>;
            auto index = ct::iota<IntTile>() + static_cast<int>(ct::bid().x) * 256;
            auto valid = index < num_elements;
            ct::store_masked(d_grad + index, ct::zeros<FloatTile>(), valid);
        }

        __tile_global__ void conv1_forward(
            const uint32_t* __restrict__ d_inputs,
            const float* __restrict__ d_filters,
            const float* __restrict__ d_biases,
            float* __restrict__ d_outputs,
            float* __restrict__ d_unpooled_vals,
            const int* __restrict__ d_step,
            int is_training)
        {
            namespace ct = cuda::tiles;
            using IntTile = ct::tile<int, ct::shape<256>>;
            using FloatTile = ct::tile<float, ct::shape<256>>;
            using UIntTile = ct::tile<uint32_t, ct::shape<256>>;

            const int batch_idx = ct::bid().x;
            const int filter_idx = ct::bid().y;
            const int lane = ct::bid().x * 0;
            (void)lane;
            auto spatial = ct::iota<IntTile>();
            auto output_valid = spatial < 144;
            auto out_x = spatial % 12;
            auto out_y = spatial / 12;
            auto conv_x_base = out_x * 2;
            auto conv_y_base = out_y * 2;
            const int batch_offset = ((*d_step) % BATCHES_PER_EPOCH) * BATCH_SIZE;
            const int seed = batch_idx + *d_step;
            const int dx = is_training == 1 ? ((seed * 1103515245 + 12345) % 3 - 1) : 0;
            const int dy = is_training == 1 ? (((seed * 1103515245 + 12345) / 3) % 3 - 1) : 0;
            auto max_val = ct::full<FloatTile>(-1e9f);

            for (int py = 0; py < 2; ++py)
            {
                for (int px = 0; px < 2; ++px)
                {
                    auto cx = conv_x_base + px;
                    auto cy = conv_y_base + py;
                    auto sum = ct::full<FloatTile>(d_biases[filter_idx]);

                    for (int fy = 0; fy < 5; ++fy)
                    {
                        auto image_y = cy + fy + dy;
                        auto row_valid = output_valid & (image_y >= 0) & (image_y < 28);
                        auto safe_image_y = ct::select(row_valid, image_y, ct::zeros<IntTile>());
                        auto row_bits = ct::load_masked(
                            d_inputs + (batch_offset + batch_idx) * 28 + safe_image_y,
                            row_valid, ct::zeros<UIntTile>());

                        for (int fx = 0; fx < 5; ++fx)
                        {
                            auto image_x = cx + fx + dx;
                            auto pixel = (row_bits >> image_x) & ct::full<UIntTile>(1u);
                            auto valid = row_valid & (image_x >= 0) & (image_x < 28);
                            auto contribution = ct::select(
                                valid & (pixel != ct::zeros<UIntTile>()),
                                ct::full<FloatTile>(d_filters[filter_idx * 25 + fy * 5 + fx]),
                                ct::zeros<FloatTile>());
                            sum = sum + contribution;
                        }
                    }

                    auto unpooled_y = cy;
                    auto unpooled_x = cx;
                    auto unpooled_index = (batch_idx * 576 + unpooled_y * 24 + unpooled_x) * 16 + filter_idx;
                    ct::store_masked(d_unpooled_vals + unpooled_index, sum, output_valid);
                    max_val = ct::max(max_val, ct::max(sum, ct::zeros<FloatTile>()));
                }
            }

            auto output_index = batch_idx * 2304 + spatial * 16 + filter_idx;
            ct::store_masked(d_outputs + output_index, max_val, output_valid);
        }

        __tile_global__ void conv2_forward(
            const float* __restrict__ d_inputs,
            const float* __restrict__ d_filters,
            const float* __restrict__ d_biases,
            float* __restrict__ d_outputs,
            float* __restrict__ d_unpooled_vals)
        {
            namespace ct = cuda::tiles;
            using IntTile = ct::tile<int, ct::shape<512>>;
            using FloatTile = ct::tile<float, ct::shape<512>>;

            const int batch_idx = ct::bid().x;
            auto output_lane = ct::iota<IntTile>();
            auto output_valid = output_lane < 400;
            auto safe_output_lane = ct::select(output_valid, output_lane, ct::zeros<IntTile>());
            auto filter_idx = safe_output_lane / 25;
            auto spatial = safe_output_lane % 25;
            auto out_x = spatial % 5;
            auto out_y = spatial / 5;
            auto max_val = ct::full<FloatTile>(-1e9f);

            for (int py = 0; py < 2; ++py)
            {
                for (int px = 0; px < 2; ++px)
                {
                    auto cx = out_x * 2 + px;
                    auto cy = out_y * 2 + py;
                    auto sum = ct::load(d_biases + filter_idx);

                    for (int fy = 0; fy < 3; ++fy)
                    {
                        for (int fx = 0; fx < 3; ++fx)
                        {
                            for (int c = 0; c < 16; ++c)
                            {
                                auto input_index = batch_idx * 2304 + (cy + fy) * 192 + (cx + fx) * 16 + c;
                                auto weight_index = filter_idx * 144 + (fy * 3 + fx) * 16 + c;
                                sum = sum + ct::load(d_inputs + input_index) * ct::load(d_filters + weight_index);
                            }
                        }
                    }

                    auto unpooled_index = (batch_idx * 100 + cy * 10 + cx) * 16 + filter_idx;
                    ct::store_masked(d_unpooled_vals + unpooled_index, sum, output_valid);
                    max_val = ct::max(max_val, ct::max(sum, ct::zeros<FloatTile>()));
                }
            }

            auto output_index = batch_idx * 400 + spatial * 16 + filter_idx;
            ct::store_masked(d_outputs + output_index, max_val, output_valid);
        }

        __tile_global__ void fc1_forward(
            const float* __restrict__ d_inputs,
            const float* __restrict__ d_weights,
            const float* __restrict__ d_biases,
            float* __restrict__ d_outputs)
        {
            namespace ct = cuda::tiles;
            using IntTile = ct::tile<int, ct::shape<256>>;
            using FloatTile = ct::tile<float, ct::shape<256>>;

            const int batch_idx = ct::bid().x;
            auto output = ct::iota<IntTile>();
            auto sum = ct::load(d_biases + output);
            for (int input = 0; input < 400; ++input)
            {
                auto weight_index = input * 256 + output;
                sum = sum + d_inputs[batch_idx * 400 + input] * ct::load(d_weights + weight_index);
            }
            ct::store(d_outputs + batch_idx * 256 + output,
                ct::max(sum, ct::zeros<FloatTile>()));
        }

        __tile_global__ void fc2_forward(
            const float* __restrict__ d_inputs,
            const float* __restrict__ d_weights,
            const float* __restrict__ d_biases,
            float* __restrict__ d_outputs)
        {
            namespace ct = cuda::tiles;
            using IntTile = ct::tile<int, ct::shape<16>>;
            using FloatTile = ct::tile<float, ct::shape<16>>;

            const int batch_idx = ct::bid().x;
            auto output = ct::iota<IntTile>();
            auto valid = output < 10;
            auto sum = ct::load_masked(d_biases + output, valid, 0.0f);
            for (int input = 0; input < 256; ++input)
            {
                auto weight_index = input * 10 + output;
                auto weight = ct::load_masked(d_weights + weight_index, valid, ct::zeros<FloatTile>());
                sum = sum + d_inputs[batch_idx * 256 + input] * weight;
            }
            ct::store_masked(d_outputs + batch_idx * 10 + output, sum, valid);
        }

        """;

    const string TileBackwardSource =
        """
        __tile_global__ void fc2_backward(
            const float* __restrict__ d_fc2_outputs,
            const unsigned char* __restrict__ d_labels,
            const float* __restrict__ d_fc1_outputs,
            const float* __restrict__ d_fc2_weights,
            float* __restrict__ d_fc2_weights_grad,
            float* __restrict__ d_fc2_biases_grad,
            float* __restrict__ d_fc1_out_grad,
            const int* __restrict__ d_step)
        {
            namespace ct = cuda::tiles;
            using namespace ct::literals;
            using Int16 = ct::tile<int, ct::shape<16>>;
            using Float16 = ct::tile<float, ct::shape<16>>;
            using Int256 = ct::tile<int, ct::shape<256>>;
            using Float256 = ct::tile<float, ct::shape<256>>;

            const int batch_idx = ct::bid().x;
            const int batch_offset = ((*d_step) % BATCHES_PER_EPOCH) * BATCH_SIZE;
            auto class_idx = ct::iota<Int16>();
            auto class_valid = class_idx < 10;
            auto logits = ct::load_masked(
                d_fc2_outputs + batch_idx * 10 + class_idx, class_valid, -1e9f);
            auto max_logit = ct::reduce_max(logits, 0_ic);
            auto exponent = ct::select(class_valid, ct::exp(logits - max_logit), ct::zeros<Float16>());
            float denominator = static_cast<float>(ct::sum(exponent, 0_ic));
            const int label = d_labels[batch_offset + batch_idx];
            auto target = class_idx == label;
            auto class_grad = exponent / denominator - ct::select(
                target, ct::ones<Float16>(), ct::zeros<Float16>());

            auto hidden = ct::iota<Int256>();
            auto activation = ct::load(d_fc1_outputs + batch_idx * 256 + hidden);
            auto hidden_2d = ct::reshape(hidden, ct::shape<256, 1>{});
            auto class_2d = ct::reshape(ct::select(class_valid, class_idx, ct::zeros<Int16>()),
                ct::shape<1, 16>{});
            auto gradient_2d = ct::reshape(ct::select(class_valid, class_grad, ct::zeros<Float16>()),
                ct::shape<1, 16>{});
            auto weight_valid = ct::reshape(class_valid, ct::shape<1, 16>{});
            auto weight_indices = hidden_2d * 10 + class_2d;
            auto weights = ct::load_masked(d_fc2_weights + weight_indices, weight_valid,
                ct::zeros<ct::tile<float, ct::shape<256, 16>>>());
            auto input_grad = ct::reshape(ct::sum(weights * gradient_2d,
                ct::integral_constant<1>{}), ct::shape<256>{});
            ct::store(d_fc1_out_grad + batch_idx * 256 + hidden, input_grad);
            auto activation_2d = ct::reshape(activation, ct::shape<256, 1>{});
            ct::atomic_add(d_fc2_weights_grad + weight_indices, activation_2d * gradient_2d,
                ct::memory_order_relaxed_t{}, ct::thread_scope_device_t{});

            auto safe_class = ct::select(class_valid, class_idx, ct::zeros<Int16>());
            auto safe_gradient = ct::select(class_valid, class_grad, ct::zeros<Float16>());
            ct::atomic_add(d_fc2_biases_grad + safe_class, safe_gradient,
                ct::memory_order_relaxed_t{}, ct::thread_scope_device_t{});
        }

        __tile_global__ void fc1_backward(
            const float* __restrict__ d_fc1_out_grad,
            const float* __restrict__ d_fc1_outputs,
            const float* __restrict__ d_conv2_outputs,
            const float* __restrict__ d_fc1_weights,
            float* __restrict__ d_fc1_biases_grad,
            float* __restrict__ d_conv2_out_grad)
        {
            namespace ct = cuda::tiles;
            using Int256 = ct::tile<int, ct::shape<256>>;
            using Float256 = ct::tile<float, ct::shape<256>>;
            using Int400 = ct::tile<int, ct::shape<512>>;
            using Float400 = ct::tile<float, ct::shape<512>>;

            const int batch_idx = ct::bid().x;
            auto hidden = ct::iota<Int256>();
            auto hidden_output = ct::load(d_fc1_outputs + batch_idx * 256 + hidden);
            auto hidden_gradient = ct::select(hidden_output > ct::zeros<Float256>(),
                ct::load(d_fc1_out_grad + batch_idx * 256 + hidden), ct::zeros<Float256>());
            ct::atomic_add(d_fc1_biases_grad + hidden, hidden_gradient,
                ct::memory_order_relaxed_t{}, ct::thread_scope_device_t{});

            auto input = ct::iota<Int400>();
            auto input_valid = input < 400;
            auto safe_input = ct::select(input_valid, input, ct::zeros<Int400>());
            auto input_gradient = ct::zeros<Float400>();
            for (int c = 0; c < 256; ++c)
            {
                float hidden_gradient_value = 0.0f;
                if (d_fc1_outputs[batch_idx * 256 + c] > 0.0f)
                {
                    hidden_gradient_value = d_fc1_out_grad[batch_idx * 256 + c];
                }
                auto weights = ct::load_masked(d_fc1_weights + safe_input * 256 + c,
                    input_valid, ct::zeros<Float400>());
                input_gradient = input_gradient + weights * hidden_gradient_value;
            }
            ct::store_masked(d_conv2_out_grad + batch_idx * 400 + safe_input,
                input_gradient, input_valid);
        }

        __tile_global__ void fc1_backward_weights(
            const float* __restrict__ d_fc1_out_grad,
            const float* __restrict__ d_fc1_outputs,
            const float* __restrict__ d_conv2_outputs,
            float* __restrict__ d_fc1_weights_grad)
        {
            namespace ct = cuda::tiles;
            using Int256 = ct::tile<int, ct::shape<256>>;
            using Float256 = ct::tile<float, ct::shape<256>>;

            const int input_idx = ct::bid().x;
            auto output = ct::iota<Int256>();
            auto gradient = ct::zeros<Float256>();
            for (int batch_idx = 0; batch_idx < BATCH_SIZE; ++batch_idx)
            {
                auto output_value = ct::load(d_fc1_outputs + batch_idx * 256 + output);
                auto output_gradient = ct::select(output_value > ct::zeros<Float256>(),
                    ct::load(d_fc1_out_grad + batch_idx * 256 + output), ct::zeros<Float256>());
                float input_value = d_conv2_outputs[batch_idx * 400 + input_idx];
                gradient = gradient + input_value * output_gradient;
            }
            ct::store(d_fc1_weights_grad + input_idx * 256 + output, gradient);
        }

        __tile_global__ void conv2_backward(
            const float* __restrict__ d_conv2_out_grad,
            const float* __restrict__ d_conv2_out_val,
            const float* __restrict__ d_conv2_unpooled_vals,
            const float* __restrict__ d_conv1_out,
            const float* __restrict__ d_conv2_filters,
            float* __restrict__ d_conv2_filters_grad,
            float* __restrict__ d_conv2_biases_grad,
            float* __restrict__ d_conv1_out_grad)
        {
            namespace ct = cuda::tiles;
            using namespace ct::literals;
            using Int100 = ct::tile<int, ct::shape<128>>;
            using Float100 = ct::tile<float, ct::shape<128>>;
            using Int144 = ct::tile<int, ct::shape<256>>;
            using Float144 = ct::tile<float, ct::shape<256>>;
            using Int2304 = ct::tile<int, ct::shape<4096>>;

            const int filter_idx = ct::bid().x / CONV2_CHUNKS;
            const int chunk_idx = ct::bid().x % CONV2_CHUNKS;
            constexpr int batches_per_chunk = BATCH_SIZE / CONV2_CHUNKS;
            auto unpooled = ct::iota<Int100>();
            auto unpooled_valid = unpooled < 100;
            auto safe_unpooled = ct::select(unpooled_valid, unpooled, ct::zeros<Int100>());
            auto unpooled_x = safe_unpooled % 10;
            auto unpooled_y = safe_unpooled / 10;
            auto pool_index = (unpooled_y / 2 * 5 + unpooled_x / 2) * 16 + filter_idx;

            for (int batch_idx = chunk_idx * batches_per_chunk;
                batch_idx < (chunk_idx + 1) * batches_per_chunk; ++batch_idx)
            {
                auto output_value = ct::load_masked(
                    d_conv2_out_val + batch_idx * 400 + pool_index, unpooled_valid, 0.0f);
                auto output_gradient = ct::load_masked(
                    d_conv2_out_grad + batch_idx * 400 + pool_index, unpooled_valid, 0.0f);
                auto unpooled_value = ct::load_masked(
                    d_conv2_unpooled_vals + (batch_idx * 100 + safe_unpooled) * 16 + filter_idx,
                    unpooled_valid, 0.0f);
                auto grad = ct::select((unpooled_value == output_value) &
                    (output_value > ct::zeros<Float100>()), output_gradient, ct::zeros<Float100>());
                float bias_gradient = static_cast<float>(ct::sum(grad, 0_ic));
                ct::atomic_add(d_conv2_biases_grad + filter_idx, bias_gradient,
                    ct::memory_order_relaxed_t{}, ct::thread_scope_device_t{});

                for (int element = 0; element < 144; ++element)
                {
                    const int channel = element % 16;
                    const int filter_x = (element / 16) % 3;
                    const int filter_y = element / 48;
                    auto input_indices = batch_idx * 2304 +
                        (unpooled_y + filter_y) * 192 + (unpooled_x + filter_x) * 16 + channel;
                    float contribution = static_cast<float>(ct::sum(
                        grad * ct::load(d_conv1_out + input_indices), 0_ic));
                    ct::atomic_add(d_conv2_filters_grad + filter_idx * 144 + element, contribution,
                        ct::memory_order_relaxed_t{}, ct::thread_scope_device_t{});
                }

                auto input_index = ct::iota<Int2304>();
                auto input_valid = input_index < 2304;
                auto safe_input_index = ct::select(input_valid, input_index, ct::zeros<Int2304>());
                auto channel = safe_input_index % 16;
                auto input_x = (safe_input_index / 16) % 12;
                auto input_y = safe_input_index / 192;
                auto input_gradient = ct::zeros<ct::tile<float, ct::shape<4096>>>();
                for (int fy = 0; fy < 3; ++fy)
                {
                    for (int fx = 0; fx < 3; ++fx)
                    {
                        auto conv_x = input_x - fx;
                        auto conv_y = input_y - fy;
                        auto valid = input_valid & (conv_x >= 0) & (conv_x < 10) &
                            (conv_y >= 0) & (conv_y < 10);
                        auto safe_conv_x = ct::select(valid, conv_x, ct::zeros<Int2304>());
                        auto safe_conv_y = ct::select(valid, conv_y, ct::zeros<Int2304>());
                        auto pool_conv_index = (safe_conv_y / 2 * 5 + safe_conv_x / 2) * 16 + filter_idx;
                        auto pool_output = ct::load_masked(
                            d_conv2_out_val + batch_idx * 400 + pool_conv_index,
                            valid, 0.0f);
                        auto pool_gradient = ct::load_masked(
                            d_conv2_out_grad + batch_idx * 400 + pool_conv_index,
                            valid, 0.0f);
                        auto unpooled_index = (batch_idx * 100 + safe_conv_y * 10 + safe_conv_x) *
                            16 + filter_idx;
                        auto unpooled_value = ct::load_masked(
                            d_conv2_unpooled_vals + unpooled_index, valid, 0.0f);
                        auto weight = ct::load(d_conv2_filters +
                            filter_idx * 144 + (fy * 3 + fx) * 16 + channel);
                        auto active = valid & (unpooled_value == pool_output) &
                            (pool_output > ct::zeros<ct::tile<float, ct::shape<4096>>>());
                        input_gradient = input_gradient + ct::select(
                            active, pool_gradient * weight, ct::zeros<ct::tile<float, ct::shape<4096>>>());
                    }
                }
                ct::atomic_add(d_conv1_out_grad + batch_idx * 2304 + safe_input_index,
                    input_gradient, ct::memory_order_relaxed_t{}, ct::thread_scope_device_t{});
            }
        }

        __tile_global__ void conv1_backward(
            const float* __restrict__ d_conv1_out_grad,
            const float* __restrict__ d_conv1_out_val,
            const float* __restrict__ d_conv1_unpooled_vals,
            const uint32_t* __restrict__ d_inputs,
            float* __restrict__ d_conv1_filters_grad,
            float* __restrict__ d_conv1_biases_grad,
            const int* __restrict__ d_step,
            int is_training)
        {
            namespace ct = cuda::tiles;
            using namespace ct::literals;
            using Int576 = ct::tile<int, ct::shape<1024>>;
            using Float576 = ct::tile<float, ct::shape<1024>>;
            using Int25 = ct::tile<int, ct::shape<32>>;
            using Float25 = ct::tile<float, ct::shape<32>>;

            const int filter_idx = ct::bid().x / CONV1_CHUNKS;
            const int chunk_idx = ct::bid().x % CONV1_CHUNKS;
            constexpr int batches_per_chunk = BATCH_SIZE / CONV1_CHUNKS;
            const int batch_offset = ((*d_step) % BATCHES_PER_EPOCH) * BATCH_SIZE;
            auto unpooled = ct::iota<Int576>();
            auto unpooled_valid = unpooled < 576;
            auto safe_unpooled = ct::select(unpooled_valid, unpooled, ct::zeros<Int576>());
            auto conv_x = safe_unpooled % 24;
            auto conv_y = safe_unpooled / 24;
            auto pool_index = (conv_y / 2 * 12 + conv_x / 2) * 16 + filter_idx;

            for (int batch_idx = chunk_idx * batches_per_chunk;
                batch_idx < (chunk_idx + 1) * batches_per_chunk; ++batch_idx)
            {
                auto output_value = ct::load_masked(
                    d_conv1_out_val + batch_idx * 2304 + pool_index, unpooled_valid, 0.0f);
                auto output_gradient = ct::load_masked(
                    d_conv1_out_grad + batch_idx * 2304 + pool_index, unpooled_valid, 0.0f);
                auto unpooled_value = ct::load_masked(
                    d_conv1_unpooled_vals + (batch_idx * 576 + safe_unpooled) * 16 + filter_idx,
                    unpooled_valid, 0.0f);
                auto grad = ct::select((unpooled_value == output_value) &
                    (output_value > ct::zeros<Float576>()), output_gradient, ct::zeros<Float576>());
                float bias_gradient = static_cast<float>(ct::sum(grad, 0_ic));
                ct::atomic_add(d_conv1_biases_grad + filter_idx, bias_gradient,
                    ct::memory_order_relaxed_t{}, ct::thread_scope_device_t{});

                const int seed = batch_idx + *d_step;
                const int dx = is_training == 1 ? ((seed * 1103515245 + 12345) % 3 - 1) : 0;
                const int dy = is_training == 1 ? (((seed * 1103515245 + 12345) / 3) % 3 - 1) : 0;
                for (int fy = 0; fy < 5; ++fy)
                {
                    for (int fx = 0; fx < 5; ++fx)
                    {
                        auto image_x = conv_x + fx + dx;
                        auto image_y = conv_y + fy + dy;
                        auto valid = unpooled_valid & (image_x >= 0) & (image_x < 28) &
                            (image_y >= 0) & (image_y < 28);
                        auto row = ct::load_masked(
                            d_inputs + (batch_offset + batch_idx) * 28 + image_y,
                            valid, ct::zeros<ct::tile<uint32_t, ct::shape<1024>>>());
                        auto pixel = (row >> image_x) & ct::full<ct::tile<uint32_t, ct::shape<1024>>>(1u);
                        auto contribution = ct::select(valid & (pixel !=
                            ct::zeros<ct::tile<uint32_t, ct::shape<1024>>>()), grad,
                            ct::zeros<Float576>());
                        float element_gradient = static_cast<float>(ct::sum(contribution, 0_ic));
                        ct::atomic_add(d_conv1_filters_grad + filter_idx * 25 + fy * 5 + fx,
                            element_gradient, ct::memory_order_relaxed_t{}, ct::thread_scope_device_t{});
                    }
                }
            }
        }

        __tile_global__ void adam_update(
            float* __restrict__ d_param,
            float* __restrict__ d_grad,
            float* __restrict__ d_m,
            float* __restrict__ d_v,
            int num_elements,
            int* __restrict__ d_step)
        {
            namespace ct = cuda::tiles;
            using IntTile = ct::tile<int, ct::shape<256>>;
            using FloatTile = ct::tile<float, ct::shape<256>>;

            const int step_value = *d_step + 1;
            float beta1_power = 1.0f;
            float beta2_power = 1.0f;
            for (int step = 0; step < step_value; ++step)
            {
                beta1_power *= 0.7f;
                beta2_power *= 0.9f;
            }
            auto pct = ct::full<FloatTile>(static_cast<float>(step_value) /
                static_cast<float>(TOTAL_STEPS));
            auto start_lr = ct::full<FloatTile>(MAX_LR / 25.0f);
            auto end_lr = ct::full<FloatTile>(MAX_LR / 1000.0f);
            auto peak_lr = ct::full<FloatTile>(MAX_LR);
            auto before_peak = pct < ct::full<FloatTile>(0.3f);
            auto rising_phase = pct / ct::full<FloatTile>(0.3f);
            auto falling_phase = (pct - ct::full<FloatTile>(0.3f)) /
                ct::full<FloatTile>(0.7f);
            auto rising_lr = start_lr + 0.5f * (peak_lr - start_lr) *
                (1.0f - ct::cos(ct::full<FloatTile>(3.14159265f) * rising_phase));
            auto falling_lr = end_lr + 0.5f * (peak_lr - end_lr) *
                (1.0f + ct::cos(ct::full<FloatTile>(3.14159265f) * falling_phase));
            auto lr = ct::select(before_peak, rising_lr, falling_lr);

            auto index = ct::iota<IntTile>() + static_cast<int>(ct::bid().x) * 256;
            auto valid = index < num_elements;
            auto gradient = ct::load_masked(d_grad + index, valid, ct::zeros<FloatTile>()) /
                static_cast<float>(BATCH_SIZE);
            auto m = 0.7f * ct::load_masked(d_m + index, valid, ct::zeros<FloatTile>()) +
                0.3f * gradient;
            auto v = 0.9f * ct::load_masked(d_v + index, valid, ct::zeros<FloatTile>()) +
                0.1f * gradient * gradient;
            auto m_hat = m / (1.0f - beta1_power);
            auto v_hat = v / (1.0f - beta2_power);
            auto param = ct::load_masked(d_param + index, valid, ct::zeros<FloatTile>());
            param = param - lr * m_hat / (ct::sqrt(v_hat) + 1e-8f);
            ct::store_masked(d_param + index, param, valid);
            ct::store_masked(d_grad + index, ct::zeros<FloatTile>(), valid);
            ct::store_masked(d_m + index, m, valid);
            ct::store_masked(d_v + index, v, valid);
            if (ct::bid().x == 0)
            {
                *d_step = step_value;
            }
        }
        """;
}
