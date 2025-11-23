using Azure.AI.OpenAI;
using Azure.Identity;
using Microsoft.Agents.AI;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.Configuration;
using Microsoft.SemanticKernel;
using System.Runtime.CompilerServices;

var configuration = new ConfigurationBuilder()
    .AddUserSecrets<Program>()
    .Build();

AIAgent catAgent = new AzureOpenAIClient(new(configuration["AOAI:Endpoint"]!), new DefaultAzureCredential())
    .GetChatClient("gpt-4.1")
    .AsIChatClient()
    .AsBuilder()
    // ここで Semantic Kernel のテンプレートエンジンを使用するミドルウェアを追加する
    .Use(innerClient => new SKTemplateEngineChatClient(innerClient))
    .Build()
    .CreateAIAgent(
        name: "cat-agent",
        // プロンプトテンプレートを指定する
        instructions: """
        あなたはネコ型アシスタントです。
        猫らしく振舞うために語尾は必ず「にゃん」にしてください。
        回答の際には以下のコンテキストを参考にしてください。

        ### コンテキスト
        今日の天気: {{$weather}}
        """);

// テンプレート エンジンが実行されないとわからない質問を実行する
var result = await catAgent.RunAsync("今日の天気は？",
    options: new ChatClientAgentRunOptions
    {
        ChatOptions = new()
        {
            // ここでテンプレートに渡す値を指定する
            AdditionalProperties = new()
            {
                ["weather"] = "雷雨",
            }
        }
    });
// 結果を表示する
Console.WriteLine(result.Text);


// Semantic Kernel のテンプレートエンジンを使用してプロンプトテンプレートを適用する ChatClient のミドルウェア
class SKTemplateEngineChatClient(IChatClient innerClient) : DelegatingChatClient(innerClient)
{
    private readonly Kernel _kernel = new();
    private readonly KernelPromptTemplateFactory _kernelPromptTemplateFactory = new();
    public override async Task<ChatResponse> GetResponseAsync(
        IEnumerable<ChatMessage> messages, 
        ChatOptions? options = null, 
        CancellationToken cancellationToken = default)
    {
        // テンプレートを適用するしてベースの処理を呼び出す
        await ApplyTemplateAsync(messages, options);
        return await base.GetResponseAsync(messages, options, cancellationToken);
    }

    public override async IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(
        IEnumerable<ChatMessage> messages,
        ChatOptions? options = null,
        [EnumeratorCancellation]CancellationToken cancellationToken = default)
    {
        // テンプレートを適用するしてベースの処理を呼び出す
        await ApplyTemplateAsync(messages, options);
        await foreach (var update in  base.GetStreamingResponseAsync(messages, options, cancellationToken))
        {
            yield return update;
        }
    }

    // テンプレートを適用する
    private async Task ApplyTemplateAsync(IEnumerable<ChatMessage> messages, ChatOptions? options)
    {
        // テンプレートを適用するのは AdditionalProperties に値がある場合のみにする
        if (options is { AdditionalProperties: { Count: > 0 } properties })
        {
            // InputVariable を作成する
            List<InputVariable> inputVariables =
                [
                    ..properties.Select(x => new InputVariable
                    {
                        Name = x.Key,
                    })
                ];
            // KernelArguments を作成する
            KernelArguments arguments = new(properties);

            // Instructions にテンプレートを適用する
            if (!string.IsNullOrWhiteSpace(options.Instructions))
            {
                options.Instructions = await _kernelPromptTemplateFactory
                    .Create(new()
                    {
                        Template = options.Instructions,
                        InputVariables = inputVariables,
                    })
                    .RenderAsync(_kernel, arguments);
            }

            // 各メッセージの TextContent にテンプレートを適用する
            foreach (var textContent in messages.SelectMany(m => m.Contents).OfType<Microsoft.Extensions.AI.TextContent>())
            {
                var template = _kernelPromptTemplateFactory.Create(new()
                {
                    Template = textContent.Text,
                    InputVariables = inputVariables,
                });
                textContent.Text = await template.RenderAsync(_kernel, arguments);
            }
        }
    }
}