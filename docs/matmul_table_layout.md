# this is the template for one forward pass (on one token) in stories 260k

# Config info: dim is 64, which is the length of the vocab embeddings/tokens, hidden dim is 172, because feed forward
# is conventionally 4 times larger, and because SwiGLU uses 3 matricies instead of 2, 2/3 * (4*64) = 170, rounded to
# the nearest multiple of 4, 172.
# then, we have 5 layers in series, 8 parallel heads, 4 KV cache heads (2 heads per kv head), a head size of 8 because
# 64 number width / 8 heads = 8 numbers per head, and we have 512 vocab embeddings. also, matricies are out by in

# the following describes the matrix multiplications and their sizes, plus a bit on intermediate steps

# the main pipeline is the forward function for llama2. first, we take in the token, which is 64x1, and normalize it 
# then we make sure the key and value vectors get put into the cache, not super important on how
# 1 : Layer 0 query weights (64x64) * the token (64x1) makes the Query vector (64x1)
# 2 : Layer 0 key weights (32x64) * the token (64x1) makes the Key vector (32x1)
# 3 : Layer 0 value weights (32x64) * the token (64x1) makes the Value vector (32x1)
# then we do the RoPE, to add the positional meaning into the tokens
# then attention is done over each head (score is q dot k, divided by sqrt(8) for mini normalization)
# then soft max, and get the sum of this head's value vector times the score of each index
# at this point, we still have a 64x1 token vector, but it has been modified by attention
# 4 : Layer 0 output weights (64x64) * the attended token (64x1) makes the Output token (64x1)
# residual add and normalize, then move on to feed forward network SwiGLU nonsense
# 5 : Layer 0 Weight 1 matrix (172x64) * the Output token (64x1) = intermediate A (172x1)
# 6 : Layer 0 Weight 3 matrix (172x64) * the Output token (64x1) = intermediate B (172x1)
# SwiGLU does it's magic that nobody really understands
# 7 : Layer 0 Weight 2 matrix (64x172) * the SwiGLU output (172x1) = Layer 0 affected token (64x1)
# do the residual add again
# The preivous steps are done 5 times, one for each layer (total of 35 matmuls)
# After the attention and feed-forward is done for each layer, we do one last normalize
# 36 : Classifier weight matrix (512x64) * the forwarded token (64x1) = Score vector (512x1) for next token chances
The total MACs for one token is the sum of all of these, at a total for 259,328 for one toten, 226,560 without classify
k and v are 2,048, query and output are 4,096, the number weight matrixes are 11,008, and the classifier is 32,768 
 
